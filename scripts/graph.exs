# One-shot: mix run scripts/graph.exs ACTION GRAPH.json [ARGS...]
# Worker:   mix run scripts/graph.exs serve  (one JSON request per line; TL-23)
case System.argv() do
  ["serve"] ->
    Tensorloom.Bridge.serve()

  [action, path | rest] ->
    g = Tensorloom.JSON.decode(File.read!(path))

    case Tensorloom.Bridge.present(Tensorloom.Bridge.run(action, g, rest)) do
      {:ok, v} when is_binary(v) ->
        IO.write(v)

      {:ok, v} ->
        IO.puts(Tensorloom.JSON.encode(v))

      {:error, diagnostics} ->
        IO.puts(Tensorloom.JSON.encode(%{diagnostics: diagnostics}))
        System.halt(2)
    end
end
