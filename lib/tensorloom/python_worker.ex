defmodule Tensorloom.PythonWorker do
  @moduledoc """
  A small pool of long-lived Python processes for `Tensorloom.Compiler` (TL-23).

  Each worker (`Tensorloom.PythonWorker.Instance`) owns one
  `python -m tensorloom.worker` process. Requests and responses are single
  JSON lines. While it handles a request, the Python process may ask this VM
  to run a graph action (`Tensorloom.Bridge.answer/1`) instead of starting
  another Elixir process.

  A request checks out an idle worker for its interpreter, or starts one while
  there are fewer workers than the limit, or waits. The limit is
  `System.schedulers_online/0` and at least two, so concurrent compiles run in
  parallel and one request that hangs never blocks every caller. A worker
  whose Python process exits is replaced on its next request. If a caller dies
  mid-request, its worker kills the Python process doing the abandoned work
  and goes back to the pool.
  """
  use GenServer

  alias Tensorloom.PythonWorker.Instance

  @doc """
  Sends `action` with `payload` to a worker for `python`.

  Returns `{:ok, output}` or `{:error, message}`, where both are the text the
  one-shot `python -m tensorloom.cli` would have printed.
  """
  def request(python, root, action, payload) do
    # System.cmd/3 looked bare names up on PATH; Port.open/2 does not.
    python = System.find_executable(python) || :erlang.error(:enoent)
    pool = server()
    worker = GenServer.call(pool, {:checkout, python, root}, :infinity)

    reply =
      try do
        GenServer.call(worker, {:request, action, payload}, :infinity)
      after
        GenServer.cast(pool, {:checkin, worker, self()})
      end

    case reply do
      {:raise, kind, reason, stack} -> :erlang.raise(kind, reason, stack)
      reply -> reply
    end
  end

  defp server do
    case GenServer.whereis(__MODULE__) do
      nil ->
        # Fewer than two workers would let one hung request block every caller.
        case GenServer.start(__MODULE__, max(System.schedulers_online(), 2), name: __MODULE__) do
          {:ok, pid} -> pid
          {:error, {:already_started, pid}} -> pid
        end

      pid ->
        pid
    end
  end

  # workers: worker pid => %{python, root, caller: nil | {pid, monitor ref}}
  # idle: python => [worker pid]; waiting: queue of {from, python, root}
  @impl true
  def init(limit) do
    # Workers are linked so they stop with the pool; their exits arrive as
    # messages, and :DOWN monitors do the bookkeeping.
    Process.flag(:trap_exit, true)
    {:ok, %{limit: limit, workers: %{}, idle: %{}, waiting: :queue.new()}}
  end

  @impl true
  def handle_call({:checkout, python, root}, from, state) do
    case grant(state, from, python, root) do
      {:ok, worker, state} -> {:reply, worker, state}
      :full -> {:noreply, %{state | waiting: :queue.in({from, python, root}, state.waiting)}}
    end
  end

  @impl true
  def handle_cast({:checkin, worker, caller}, state) do
    case state.workers do
      %{^worker => %{caller: {^caller, ref}}} ->
        Process.demonitor(ref, [:flush])
        {:noreply, serve_waiting(release(state, worker))}

      _ ->
        {:noreply, state}
    end
  end

  @impl true
  def handle_info({:DOWN, ref, :process, pid, _}, state) do
    case state.workers do
      %{^pid => info} ->
        # A worker stopped: forget it and use the free slot.
        with {_, caller_ref} <- info.caller, do: Process.demonitor(caller_ref, [:flush])
        {:noreply, serve_waiting(forget(state, pid))}

      _ ->
        # A caller died. If it held a worker, the worker sees that too and
        # kills the Python process doing the abandoned work. It goes back to
        # the pool now; a request sent to it meanwhile waits in its mailbox.
        case Enum.find(state.workers, fn {_, info} -> info.caller == {pid, ref} end) do
          {worker, _} -> {:noreply, serve_waiting(release(state, worker))}
          nil -> {:noreply, state}
        end
    end
  end

  def handle_info(_message, state), do: {:noreply, state}

  # Hands `from` an idle worker for `python`, or a new one if there is room.
  # At the limit, an idle worker for another interpreter is replaced.
  defp grant(state, {caller, _}, python, root) do
    case Map.get(state.idle, python, []) do
      [worker | rest] ->
        state = %{state | idle: Map.put(state.idle, python, rest)}
        {:ok, worker, put_in(state.workers[worker].caller, {caller, Process.monitor(caller)})}

      [] ->
        state =
          if map_size(state.workers) >= state.limit, do: evict_idle(state), else: state

        if map_size(state.workers) < state.limit do
          {:ok, worker} = GenServer.start_link(Instance, {python, root})
          Process.monitor(worker)
          info = %{python: python, root: root, caller: {caller, Process.monitor(caller)}}
          {:ok, worker, put_in(state.workers[worker], info)}
        else
          :full
        end
    end
  end

  defp evict_idle(state) do
    case Enum.find(state.idle, fn {_, workers} -> workers != [] end) do
      {_, [worker | _]} ->
        Process.exit(worker, :kill)
        forget(state, worker)

      nil ->
        state
    end
  end

  defp release(state, worker) do
    python = state.workers[worker].python
    state = put_in(state.workers[worker].caller, nil)
    %{state | idle: Map.update(state.idle, python, [worker], &[worker | &1])}
  end

  defp forget(state, worker) do
    %{
      state
      | workers: Map.delete(state.workers, worker),
        idle: Map.new(state.idle, fn {python, ws} -> {python, List.delete(ws, worker)} end)
    }
  end

  defp serve_waiting(state) do
    case :queue.out(state.waiting) do
      {{:value, {{caller, _} = from, python, root}}, rest} ->
        state = %{state | waiting: rest}

        cond do
          not Process.alive?(caller) ->
            serve_waiting(state)

          true ->
            case grant(state, from, python, root) do
              {:ok, worker, state} ->
                GenServer.reply(from, worker)
                serve_waiting(state)

              :full ->
                %{state | waiting: :queue.in_r({from, python, root}, state.waiting)}
            end
        end

      {:empty, _} ->
        state
    end
  end
end

defmodule Tensorloom.PythonWorker.Instance do
  @moduledoc false
  # Owns one `python -m tensorloom.worker` process and serves one request at
  # a time. Tensorloom.PythonWorker hands it to one caller at a time.
  #
  # The process starts through /bin/sh. Requests reach it on descriptor 3 and
  # responses leave on 4 (:nouse_stdio), so nothing a wrapper, the interpreter
  # or an import prints can reach the protocol. Its standard output and error
  # are appended to a log in a directory only this OS user can enter, its
  # standard input is /dev/null, and this VM's standard error is kept on
  # descriptor 5 (see python/tensorloom/worker.py). The process empties the
  # log after each request and puts what it printed into failure messages. If
  # it dies mid-request, the log holds what it printed, and that is the
  # failure message, as System.cmd/3 with stderr_to_stdout gave the one-shot
  # command.
  use GenServer

  @launch ~S|exec "$0" -m tensorloom.worker "$1" 5>&2 1>>"$1" 2>&1 0</dev/null|

  @impl true
  def init({python, root}), do: {:ok, %{python: python, root: root, port: nil, log: nil}}

  @impl true
  def handle_call({:request, action, payload}, {caller, _}, state) do
    if Process.alive?(caller) do
      ref = Process.monitor(caller)

      try do
        serve(state, %{"action" => action, "request" => payload}, ref)
      after
        Process.demonitor(ref, [:flush])
      end
    else
      # Abandoned before it started: nobody will read the reply.
      {:reply, {:error, "caller exited"}, state}
    end
  end

  @impl true
  def handle_info({port, {:exit_status, _}}, %{port: port} = state) do
    discard_log(state.log)
    {:noreply, closed(state)}
  end

  def handle_info(_message, state), do: {:noreply, state}

  defp serve(state, request, ref) do
    state = dispatch(state, request)

    try do
      await(state.port, [], ref)
    catch
      kind, reason ->
        stop(state.port)
        {:reply, {:raise, kind, reason, __STACKTRACE__}, closed(state)}
    else
      {:exited, _status} ->
        {:reply, {:error, take_log(state.log)}, closed(state)}

      {:garbled, line} ->
        printed = read_log(state.log)
        stop(state.port)
        {:reply, {:error, printed <> "unexpected python worker output: " <> line}, closed(state)}

      :abandoned ->
        # The caller died. Stop the work it asked for, at whatever stage.
        kill(state.port)
        discard_log(state.log)
        {:reply, {:error, "caller exited"}, closed(state)}

      reply ->
        {:reply, reply, state}
    end
  catch
    # Starting the interpreter failed, as System.cmd/3 would have.
    kind, reason -> {:reply, {:raise, kind, reason, __STACKTRACE__}, closed(state)}
  end

  # Sends the request, starting a Python process if there is no live one. A
  # process that exited between requests may still be in the state: its
  # exit_status message can be queued behind this request. A closed port is
  # replaced, never reused.
  defp dispatch(%{port: port} = state, request) do
    with true <- port != nil and Port.info(port) != nil,
         :ok <- try_send(port, request) do
      state
    else
      _ ->
        discard_log(state.log)
        state = open(state)
        send_line(state.port, request)
        state
    end
  end

  defp try_send(port, request) do
    send_line(port, request)
    :ok
  rescue
    ArgumentError -> :closed
  end

  defp open(state) do
    log = Path.join(private_dir(), "output.log")
    File.write!(log, "")

    port =
      Port.open({:spawn_executable, "/bin/sh"}, [
        :binary,
        :exit_status,
        :nouse_stdio,
        {:line, 65_536},
        {:cd, state.root},
        {:env, [{~c"PYTHONPATH", String.to_charlist(Path.join(state.root, "python"))}]},
        {:args, ["-c", @launch, state.python, log]}
      ])

    %{state | port: port, log: log}
  end

  # A new directory only this OS user can enter. File.mkdir/1 fails on any
  # existing path, a symlink included, and nobody else can create entries in
  # the directory, so nothing in it can be redirected or read by others.
  defp private_dir(attempts \\ 10) do
    dir =
      Path.join(
        System.tmp_dir!(),
        "tensorloom-python-#{System.pid()}-#{System.unique_integer([:positive])}"
      )

    case File.mkdir(dir) do
      :ok ->
        File.chmod!(dir, 0o700)
        dir

      {:error, :eexist} when attempts > 1 ->
        private_dir(attempts - 1)

      {:error, reason} ->
        raise File.Error, reason: reason, action: "make directory", path: dir
    end
  end

  # A Python process that exits normally removes its own log and directory.
  defp closed(state), do: %{state | port: nil, log: nil}

  defp read_log(nil), do: ""

  defp read_log(log) do
    case File.read(log) do
      {:ok, data} -> String.replace_invalid(data)
      {:error, _} -> ""
    end
  end

  defp take_log(log) do
    printed = read_log(log)
    discard_log(log)
    printed
  end

  defp discard_log(nil), do: :ok

  defp discard_log(log) do
    File.rm(log)
    File.rmdir(Path.dirname(log))
  end

  defp kill(port) do
    with {:os_pid, os_pid} <- Port.info(port, :os_pid), do: :os.cmd(~c"kill -KILL #{os_pid}")
    stop(port)
  end

  defp await(port, acc, ref) do
    receive do
      {^port, {:data, {:noeol, chunk}}} ->
        await(port, [acc, chunk], ref)

      {^port, {:data, {:eol, chunk}}} ->
        line = IO.iodata_to_binary([acc, chunk])

        case decode(line) do
          %{"call" => call} ->
            send_line(port, %{"reply" => Tensorloom.Bridge.answer(call)})
            await(port, [], ref)

          %{"output" => output} when is_binary(output) ->
            {:ok, output}

          %{"error" => message} when is_binary(message) ->
            {:error, message}

          _ ->
            {:garbled, line}
        end

      {^port, {:exit_status, status}} ->
        {:exited, status}

      {:DOWN, ^ref, :process, _, _} ->
        :abandoned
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
