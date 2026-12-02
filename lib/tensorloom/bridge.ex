defmodule Tensorloom.Bridge do
  @moduledoc """
  The Elixir end of the Python bridge (TL-23).

  `scripts/graph.exs` runs one action per process. `serve/0` runs the same
  actions for a long-lived worker that reads one JSON request per line and
  writes one JSON response per line.
  """

  @doc "Runs one graph action, as `scripts/graph.exs` names it."
  def run(action, g, rest) do
    case action do
      "validate" ->
        Tensorloom.validate(g)

      "infer_region" ->
        Tensorloom.Inference.run(g, %{})

      "infer_many" ->
        {:ok,
         Enum.map(g, fn graph ->
           case Tensorloom.infer(graph) do
             {:ok, info} -> %{"result" => info.result}
             {:error, ds} -> %{"diagnostics" => ds}
           end
         end)}

      "infer" ->
        Tensorloom.infer(g)

      "expand" ->
        Tensorloom.expand(g)

      "collapse" ->
        Tensorloom.collapse(g, rest)

      "resolve" ->
        Tensorloom.resolve(g, Tensorloom.JSON.decode(hd(rest)))

      "compile" ->
        Tensorloom.compile(g, lowering: String.to_existing_atom(List.first(rest) || "expanded"))
    end
  end

  @doc false
  def present({:ok, %{types: types, result: value, constraints: cs}}),
    do: {:ok, %{types: types, result: value, constraints: cs}}

  def present(result), do: result

  @doc """
  Answers one decoded request map with a response map.

  `{"action", "graph", "args"}` gives `{"ok" => value}` or
  `{"diagnostics" => [...]}`. An exception gives `{"crash" => text}`, which
  the caller reports as the one-shot script's crash would be reported.
  """
  def answer(%{"action" => action, "graph" => g} = request) do
    case present(run(action, g, Map.get(request, "args", []))) do
      {:ok, value} -> %{"ok" => value}
      {:error, diagnostics} -> %{"diagnostics" => diagnostics}
    end
  rescue
    e -> %{"crash" => Exception.format(:error, e, __STACKTRACE__)}
  catch
    kind, reason -> %{"crash" => Exception.format(kind, reason, __STACKTRACE__)}
  end

  @doc """
  Serves requests on standard input until it closes.

  Responses are the only output on standard output; anything else the actions
  print goes to standard error.
  """
  def serve do
    out = Process.group_leader()
    # The lines are UTF-8 whatever the locale. Erlang's standard I/O follows
    # the locale, and under a Latin-1 one it would corrupt non-ASCII text.
    :ok = :io.setopts(out, encoding: :unicode)
    :ok = :io.setopts(:standard_error, encoding: :unicode)
    Process.group_leader(self(), Process.whereis(:standard_error))
    reply(out, %{"ready" => true})
    loop(out)
  end

  defp loop(out) do
    case IO.read(out, :line) do
      :eof ->
        :ok

      {:error, reason} ->
        exit({:stdin, reason})

      line ->
        response =
          try do
            answer(Tensorloom.JSON.decode(line))
          rescue
            e -> %{"crash" => Exception.format(:error, e, __STACKTRACE__)}
          end

        reply(out, response)
        loop(out)
    end
  end

  defp reply(out, response), do: IO.write(out, [Tensorloom.JSON.encode(response), ?\n])
end
