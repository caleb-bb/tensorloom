defmodule Tensorloom.PythonWorker do
  @moduledoc """
  One long-lived Python process per interpreter for `Tensorloom.Compiler` (TL-23).

  Requests and responses are single JSON lines. While it handles a request,
  the Python process may ask this VM to run a graph action
  (`Tensorloom.Bridge.answer/1`) instead of starting another Elixir process.
  A worker that exits is replaced on the next request.
  """
  use GenServer

  @doc """
  Sends `action` with `payload` to the worker for `python`.

  Returns `{:ok, output}` or `{:error, message}`, where both are the text the
  one-shot `python -m tensorloom.cli` would have printed.
  """
  def request(python, root, action, payload) do
    # System.cmd/3 looked bare names up on PATH; Port.open/2 does not.
    python = System.find_executable(python) || :erlang.error(:enoent)

    case GenServer.call(server(), {:request, python, root, action, payload}, :infinity) do
      {:raise, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
      reply -> reply
    end
  end

  defp server do
    case GenServer.whereis(__MODULE__) do
      nil ->
        case GenServer.start(__MODULE__, %{}, name: __MODULE__) do
          {:ok, pid} -> pid
          {:error, {:already_started, pid}} -> pid
        end

      pid ->
        pid
    end
  end

  @impl true
  def init(ports), do: {:ok, ports}

  @impl true
  def handle_call({:request, python, root, action, payload}, _from, ports) do
    port = dispatch(ports, python, root, %{"action" => action, "request" => payload})
    ports = Map.put(ports, python, port)

    try do
      await(port, [])
    catch
      kind, reason ->
        stop(port)
        {:reply, {:raise, kind, reason, __STACKTRACE__}, Map.delete(ports, python)}
    else
      {:exited, status} ->
        {:reply, {:error, "python worker exited with status #{status}"},
         Map.delete(ports, python)}

      {:garbled, line} ->
        stop(port)
        {:reply, {:error, "unexpected python worker output: " <> line}, Map.delete(ports, python)}

      reply ->
        {:reply, reply, ports}
    end
  catch
    # Starting the interpreter failed, as System.cmd/3 would have.
    kind, reason -> {:reply, {:raise, kind, reason, __STACKTRACE__}, ports}
  end

  @impl true
  def handle_info({port, {:exit_status, _}}, ports),
    do: {:noreply, Map.reject(ports, fn {_, p} -> p == port end)}

  def handle_info(_message, ports), do: {:noreply, ports}

  # Sends the request and returns the port it went to. A worker that exited
  # between requests may still be in `ports`: its exit_status message can be
  # queued behind this request. A closed port is replaced, never reused.
  defp dispatch(ports, python, root, request) do
    with {:ok, port} <- Map.fetch(ports, python),
         true <- Port.info(port) != nil,
         :ok <- try_send(port, request) do
      port
    else
      _ ->
        port = open(python, root)
        send_line(port, request)
        port
    end
  end

  defp try_send(port, request) do
    send_line(port, request)
    :ok
  rescue
    ArgumentError -> :closed
  end

  defp open(python, root) do
    Port.open({:spawn_executable, python}, [
      :binary,
      :exit_status,
      {:line, 65_536},
      {:cd, root},
      {:env, [{~c"PYTHONPATH", String.to_charlist(Path.join(root, "python"))}]},
      {:args, ["-m", "tensorloom.worker"]}
    ])
  end

  defp await(port, acc) do
    receive do
      {^port, {:data, {:noeol, chunk}}} ->
        await(port, [acc, chunk])

      {^port, {:data, {:eol, chunk}}} ->
        line = IO.iodata_to_binary([acc, chunk])

        case decode(line) do
          %{"call" => call} ->
            send_line(port, %{"reply" => Tensorloom.Bridge.answer(call)})
            await(port, [])

          %{"output" => output} when is_binary(output) ->
            {:ok, output}

          %{"error" => message} when is_binary(message) ->
            {:error, message}

          _ ->
            {:garbled, line}
        end

      {^port, {:exit_status, status}} ->
        {:exited, status}
    end
  end

  defp stop(port) do
    Port.close(port)
  rescue
    ArgumentError -> :ok
  end

  defp decode(line) do
    Tensorloom.JSON.decode(line)
  rescue
    _ -> nil
  end

  defp send_line(port, message),
    do: Port.command(port, [Tensorloom.JSON.encode(message), ?\n])
end
