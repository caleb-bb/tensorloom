defmodule Tensorloom.CoreTest do
  use ExUnit.Case, async: true
  use ExUnitProperties
  alias Tensorloom, as: P
  alias Tensorloom.Shape, as: S

  defp one(shape) do
    P.graph([P.input("x", P.tensor(shape))], [P.op("a", "relu", [P.ref("x")])], P.ref("a"))
  end

  test "zero extents broadcast with one but not arbitrary axes" do
    assert S.broadcast([0, 3], [1, 3]) == [0, 3]
    assert catch_throw(S.broadcast([0], [2])) == {:shape, "incompatible broadcast {0, 2}"}

    for a <- 0..4, b <- 0..4 do
      expected =
        cond do
          a == b -> a
          a == 1 -> b
          b == 1 -> a
          true -> :invalid
        end

      if expected == :invalid do
        assert catch_throw(S.broadcast([a], [b]))
      else
        assert S.broadcast([a], [b]) == [expected]
      end
    end
  end

  test "vector and batched matmul including zero inner dimension" do
    assert S.matmul([3], [3]) == []
    assert S.matmul([2, 3], [3]) == [2]
    assert S.matmul([3], [2, 3, 5]) == [2, 5]
    assert S.matmul([7, 1, 2, 0], [4, 0, 5]) == [7, 4, 2, 5]
    assert catch_throw(S.matmul([], [1]))
    assert catch_throw(S.matmul([2], [3]))
  end

  test "reshape disallows ambiguous zeros and inexact products" do
    assert S.reshape([0, 3], [3, 0]) == [3, 0]
    assert S.reshape([2, 3], [-1, 2]) == [3, 2]
    assert S.reshape([], []) == []
    assert catch_throw(S.reshape([0, 3], [0, -1]))
    assert catch_throw(S.reshape([2, 3], [4, -1]))
    assert catch_throw(S.reshape([2, 3], [-1, -1]))
  end

  property "constructed compatible batches preserve outer matrix dimensions" do
    check all(
            batch <- list_of(integer(0..5), max_length: 3),
            m <- integer(0..5),
            k <- integer(0..5),
            n <- integer(0..5)
          ) do
      assert S.matmul(batch ++ [m, k], [k, n]) == batch ++ [m, n]
    end
  end

  property "transpose is involutive on constructed valid axes" do
    check all(s <- list_of(integer(0..9), min_length: 1, max_length: 5), seed <- integer(0..100)) do
      a = rem(seed, length(s))
      b = rem(div(seed, 2), length(s))
      assert S.transpose(S.transpose(s, a, b), a, b) == s
    end
  end

  test "slice clips Python bounds and positive strides" do
    assert S.slice([5], 0, -10, 10) == [5]
    assert S.slice([5], 0, 4, 1) == [0]
    assert S.slice([5], 0, 0, 5, 2) == [3]
    assert catch_throw(S.slice([5], 0, 0, 5, -1))
  end

  test "empty scalar reductions retain rank zero" do
    assert S.reduce([], nil) == []
    assert S.reduce([2, 0, 3], 1) == [2, 3]
    assert S.reduce([2, 0, 3], 1, true) == [2, 1, 3]
  end

  test "ordered graphs reject cycles dangling captures and unknown operations" do
    g = one([2])
    assert {:ok, ^g} = P.validate(g)

    assert {:error, [%{op: "a"}]} =
             P.validate(put_in(g, ["ops", Access.at(0), "args"], [P.ref("missing")]))

    assert {:error, [%{code: "unsupported-operation"}]} =
             P.validate(put_in(g, ["ops", Access.at(0), "op"], "surprise"))

    assert {:error, _} = P.validate(Map.put(g, "ops", g["ops"] ++ g["ops"]))
    r = P.graph([], [], P.ref("x"))
    call = P.graph(g["inputs"], [P.op("a", "call", [], %{}, %{"body" => r})], P.ref("a"))
    assert {:error, _} = P.validate(call)
  end

  test "validation includes shape incompatibilities and operation identity" do
    g =
      P.graph(
        [P.input("a", P.tensor([2, 3])), P.input("b", P.tensor([4, 5]))],
        [P.op("bad", "matmul", [P.ref("a"), P.ref("b")])],
        P.ref("bad")
      )

    assert {:error, [%{op: "bad", code: "shape-error"}]} = P.validate(g)
  end

  test "JSON round trips actual nulls and preserves arbitrary metadata" do
    g = one([0, 3]) |> Map.put("source", %{"line" => 4, "path" => "example"})
    assert {:ok, json} = P.encode(g)
    assert json =~ "null"
    refute json =~ "\"nil\""
    assert {:ok, ^g} = P.decode(json)
    assert {:error, _} = P.decode("{")
    assert {:error, _} = P.decode("{\"version\":2}")
  end

  test "symbolic dimensions emit constraints and concrete bindings discharge them" do
    g =
      P.graph(
        [P.input("x", P.tensor(["batch", 3])), P.input("y", P.tensor(["other", 3]))],
        [P.op("z", "add", [P.ref("x"), P.ref("y")])],
        P.ref("z")
      )

    assert {:ok, %{constraints: [_]}} = P.infer(g)

    assert {:ok, %{constraints: [], result: %{"shape" => [4, 3]}}} =
             P.infer(g, %{"batch" => 4, "other" => 1})

    assert {:error, [%{op: "z"}]} = P.infer(g, %{"batch" => 4, "other" => 2})
  end

  test "incompatible branch results and unbudgeted loops are rejected" do
    t = P.tensor([2])
    a = P.graph([P.input("x", t)], [], P.ref("x"))
    b = P.graph([P.input("x", t)], [P.op("r", "sum", [P.ref("x")])], P.ref("r"))
    inputs = [P.input("x", t), P.input("p", P.scalar())]

    g =
      P.graph(
        inputs,
        [P.op("r", "branch", [P.ref("p"), P.ref("x")], %{}, %{"true" => a, "false" => b})],
        P.ref("r")
      )

    assert {:error, [%{op: "r"}]} = P.validate(g)

    loop =
      P.graph([hd(inputs)], [P.op("r", "loop", [P.ref("x")], %{}, %{"body" => a})], P.ref("r"))

    assert {:error, _} = P.validate(loop)
  end

  test "collapse rejects dependence cycles and crossed effects" do
    t = P.tensor([2])
    inputs = [P.input("x", t)]

    g =
      P.graph(
        inputs,
        [
          P.op("a", "relu", [P.ref("x")]),
          P.op("b", "relu", [P.ref("a")]),
          P.op("c", "add", [P.ref("a"), P.ref("b")])
        ],
        P.ref("c")
      )

    assert {:error, _} = P.collapse(g, ["a", "c"])

    g =
      P.graph(
        inputs,
        [
          P.op("a", "rand_like", [P.ref("x")]),
          P.op("b", "rand_like", [P.ref("x")]),
          P.op("c", "rand_like", [P.ref("x")])
        ],
        %{"tuple" => [P.ref("a"), P.ref("b"), P.ref("c")]}
      )

    assert {:error, _} = P.collapse(g, ["a", "c"])
  end

  property "collapse preserves multiple outgoing interfaces and state identity" do
    check all(n <- integer(0..8)) do
      g = one([n])
      g = Map.put(g, "result", %{"tuple" => [P.ref("a"), P.ref("x")]})
      assert {:ok, c} = P.collapse(g, ["a"])
      assert {:ok, e} = P.expand(c)
      assert {:ok, left} = P.infer(g)
      assert {:ok, right} = P.infer(e)
      assert left.result == right.result
      assert {:ok, ^e} = P.expand(e)
    end
  end
end

defmodule Tensorloom.NegativeControlsTest do
  use ExUnit.Case, async: true

  test "broadcast conformance rejects the max extent mutant" do
    cases = [{0, 1, 0}, {1, 0, 0}, {0, 0, 0}, {2, 1, 2}, {1, 3, 3}]
    conforms = fn f -> Enum.all?(cases, fn {a, b, c} -> f.([a], [b]) == [c] end) end
    assert conforms.(&Tensorloom.Shape.broadcast/2)
    refute conforms.(fn [a], [b] -> [max(a, b)] end)
  end
end

defmodule Tensorloom.AdditionalCoreTest do
  use ExUnit.Case, async: true
  alias Tensorloom, as: P

  test "collapse cannot move a pure buffer read across mutation" do
    t = P.tensor([2])
    state = [%{"id" => "b", "kind" => "buffer", "type" => t, "data" => [1, 2]}]

    g =
      P.graph(
        [P.input("x", t)],
        [
          P.op("a", "add", [P.ref("b"), P.ref("x")]),
          P.op("write", "copy_buffer", [P.ref("b"), P.ref("x")]),
          P.op("c", "relu", [P.ref("a")])
        ],
        P.ref("c"),
        state
      )

    assert {:ok, _} = P.validate(g)
    assert {:error, _} = P.collapse(g, ["a", "c"])
    constant = put_in(g, ["state", Access.at(0), "kind"], "constant")
    assert {:error, [%{op: "write"}]} = P.validate(constant)
  end

  test "resolved decisions are compatible idempotent and reject conflicts" do
    t = P.tensor([2])
    body = P.graph([P.input("x", t)], [], P.ref("x"))

    g =
      P.graph(
        [P.input("x", t), P.input("p", P.scalar())],
        [P.op("r", "branch", [P.ref("p"), P.ref("x")], %{}, %{"true" => body, "false" => body})],
        P.ref("r")
      )

    assert {:ok, a} = P.resolve(g, %{"r" => true})
    assert {:ok, ^a} = P.resolve(a, %{"r" => true})
    assert {:error, _} = P.resolve(a, %{"r" => false})
  end

  test "fixed count loops expand to stable acyclic wiring including zero" do
    t = P.tensor([2])
    body = P.graph([P.input("x", t)], [P.op("a", "relu", [P.ref("x")])], P.ref("a"))

    for n <- [0, 1, 4] do
      g =
        P.graph(
          [P.input("x", t)],
          [P.op("loop", "loop", [P.ref("x")], %{"count" => n}, %{"body" => body})],
          P.ref("loop")
        )

      assert {:ok, e} = P.expand(g)
      refute Enum.any?(e["ops"], &(&1["op"] in ["call", "loop"]))
      assert {:ok, ^e} = P.expand(e)
      assert {:ok, %{result: ^t}} = P.infer(e)
    end
  end
end

defmodule Tensorloom.TopologyTest do
  use ExUnit.Case, async: true
  alias Tensorloom, as: P
  alias Tensorloom.Topology, as: T

  test "wiring preserves fanout values and join argument order" do
    v = P.ref("x")
    assert T.fork(v, 3) == [v, v, v]
    assert T.fork(v, 0) == []
    node = T.join("subtract", "sub", [P.literal(2), P.literal(7)])
    assert node["args"] == [P.literal(2), P.literal(7)]
    assert T.pipe(v, node, 1)["args"] == [P.literal(2), v]
    assert T.swap([:a, :b, :c], [2, 0, 1]) == [:c, :a, :b]
    assert T.swap(T.swap([:a, :b, :c], [2, 0, 1]), T.inverse([2, 0, 1])) == [:a, :b, :c]
    assert_raise ArgumentError, fn -> T.swap([:a, :b], [0, 0]) end
  end

  test "pure parallel regions preserve order and reject effects or cross dependencies" do
    t = P.tensor([2])
    inputs = [P.input("x", t)]
    body = P.graph([P.input("arg", t)], [P.op("a", "neg", [P.ref("arg")])], P.ref("a"))
    tracks = [%{region: body, args: [P.ref("x")]}, %{region: body, args: [P.ref("x")]}]
    assert {:ok, g} = T.parallel(inputs, tracks)
    assert {:ok, %{result: %{"kind" => "tuple", "items" => [^t, ^t]}}} = P.infer(g)
    effect = put_in(body, ["ops", Access.at(0), "op"], "rand_like")
    assert {:error, _} = T.parallel(inputs, [%{region: effect, args: [P.ref("x")]}])
    assert {:error, _} = T.parallel(inputs, [%{region: body, args: [P.ref("parallel_0")]}])
  end
end

defmodule Tensorloom.BufferRewriteTest do
  use ExUnit.Case, async: true
  alias Tensorloom, as: P

  test "collapse and expansion preserve mutable buffer capabilities through structured results" do
    t = P.tensor([2])
    state = [%{"id" => "buffer", "kind" => "buffer", "type" => t, "data" => [1, 2]}]

    g =
      P.graph(
        [P.input("x", t)],
        [
          P.op("alias", "identity", [P.ref("buffer")]),
          P.op("write", "copy_buffer", [P.ref("alias"), P.ref("x")])
        ],
        P.ref("write"),
        state
      )

    assert {:ok, ^g} = P.validate(g)
    assert {:ok, c} = P.collapse(g, ["alias"])
    assert {:ok, e} = P.expand(c)
    assert {:ok, _} = P.validate(e)

    for variant <- [g, c, e] do
      constant = put_in(variant, ["state", Access.at(0), "kind"], "constant")
      assert {:error, _} = P.validate(constant)
    end
  end
end

defmodule Tensorloom.PythonWorkerTest do
  # One shared worker pool: these tests observe its processes.
  use ExUnit.Case, async: false
  alias Tensorloom, as: P

  @root Path.expand("..", __DIR__)
  @python Path.join(@root, ".venv/bin/python")

  # The one-shot command's own graph actions run in the dev build (see
  # python/tensorloom/compiler.py), while this VM runs the test build. Build
  # dev from the same sources first, so the comparisons below hold even when
  # only `mix test` was run.
  setup_all do
    {output, status} =
      System.cmd("mix", ["compile"], cd: @root, env: [{"MIX_ENV", "dev"}], stderr_to_stdout: true)

    assert status == 0, "MIX_ENV=dev mix compile failed:\n" <> output
    :ok
  end

  defp relu,
    do: P.graph([P.input("x", P.tensor([2]))], [P.op("y", "relu", [P.ref("x")])], P.ref("y"))

  # The idle worker the next request for @python will get (idle workers are
  # reused most recent first).
  defp next_worker do
    %{idle: %{@python => [worker | _]}} = :sys.get_state(Tensorloom.PythonWorker)
    worker
  end

  defp worker_port, do: :sys.get_state(next_worker()).port

  # The removed per-call bridge: one `python -m tensorloom.cli` process, with
  # standard error merged into its output.
  defp one_shot(action, payload, python \\ @python) do
    path =
      Path.join(System.tmp_dir!(), "tensorloom-test-#{System.unique_integer([:positive])}.json")

    File.write!(path, Tensorloom.JSON.encode(payload))

    try do
      System.cmd(python, ["-m", "tensorloom.cli", action, path],
        cd: @root,
        env: [{"PYTHONPATH", Path.join(@root, "python")}],
        stderr_to_stdout: true
      )
    after
      File.rm(path)
    end
  end

  # An interpreter that runs @python after `prelude`, a line of shell.
  defp interpreter(prelude) do
    dir = Path.join(System.tmp_dir!(), "tensorloom-python-#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)
    path = Path.join(dir, "python")
    File.write!(path, "#!/bin/sh\n#{prelude}\nexec '#{@python}' \"$@\"\n")
    File.chmod!(path, 0o755)
    path
  end

  defp failing_export do
    %{
      "graph" => relu(),
      "lowering" => "native",
      "profile" => "export",
      "examples" => [[true, "a"]],
      "path" => Path.join(System.tmp_dir!(), "tensorloom-unused.pt2"),
      "dynamic_dims" => %{}
    }
  end

  defp export(request, opts) do
    P.compile(
      request["graph"],
      [
        lowering: :native,
        profile: :export,
        example_inputs: request["examples"],
        path: request["path"]
      ] ++ opts
    )
  end

  test "the worker returns what the one-shot command prints" do
    payload = %{"graph" => relu(), "lowering" => "native", "profile" => "eager"}
    {source, 0} = one_shot("compile", payload)
    assert P.compile(relu(), lowering: :native) == {:ok, source}

    {message, 2} = one_shot("export", failing_export())

    assert export(failing_export(), []) ==
             {:error, [%{op: "compile", code: "backend-error", message: message}]}
  end

  test "a failure message starts with what Python printed, as the one-shot command's does" do
    python = interpreter("echo 'printed before the failure' >&2")
    {message, 2} = one_shot("export", failing_export(), python)
    assert message =~ "printed before the failure"

    assert export(failing_export(), python: python) ==
             {:error, [%{op: "compile", code: "backend-error", message: message}]}

    # Output from a successful request is not mixed into the result.
    assert {:ok, source} = P.compile(relu(), lowering: :native, python: python)
    refute source =~ "printed before the failure"
  end

  test "a worker that dies mid-request reports what it printed, as the one-shot command did" do
    # Every request prints, then ends the process. The crash comes from inside
    # Python on purpose: a signal from outside is process-directed, and with
    # torch's threads it can be handled on another thread while the main
    # thread finishes the request.
    dir = Path.join(System.tmp_dir!(), "tensorloom-site-#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)

    # Patched before tensorloom.cli imports it, in the worker and in
    # `python -m tensorloom.cli` alike.
    File.write!(Path.join(dir, "sitecustomize.py"), """
    import os
    import sys
    import tensorloom.compiler


    def compile_source(*args):
        print("printed by the dying worker", file=sys.stderr, flush=True)
        os._exit(3)


    tensorloom.compiler.compile_source = compile_source
    """)

    python = interpreter(~s|export PYTHONPATH="#{dir}:$PYTHONPATH"|)
    payload = %{"graph" => relu(), "lowering" => "native", "profile" => "eager"}
    {printed, 3} = one_shot("compile", payload, python)
    assert printed =~ "printed by the dying worker"

    assert P.compile(relu(), lowering: :native, python: python) ==
             {:error, [%{op: "compile", code: "backend-error", message: printed}]}
  end

  test "requests reuse one Python process, which is replaced if it exits" do
    assert {:ok, source} = P.compile(relu(), lowering: :native)
    port = worker_port()
    {:os_pid, os_pid} = Port.info(port, :os_pid)
    assert {:ok, ^source} = P.compile(relu(), lowering: :native)
    assert worker_port() == port

    {_, 0} = System.cmd("kill", [Integer.to_string(os_pid)])
    wait_until(fn -> Port.info(port) == nil end)

    assert {:ok, ^source} = P.compile(relu(), lowering: :native)
    refute worker_port() == port
  end

  test "a request queued before the worker's exit is noticed gets a fresh worker" do
    assert {:ok, source} = P.compile(relu(), lowering: :native)
    worker = next_worker()
    port = worker_port()
    {:os_pid, os_pid} = Port.info(port, :os_pid)

    # Queue a request, then let the Python process die, so its exit_status
    # message arrives behind the request.
    :sys.suspend(worker)
    task = Task.async(fn -> P.compile(relu(), lowering: :native) end)
    wait_until(fn -> elem(Process.info(worker, :message_queue_len), 1) >= 1 end)
    {_, 0} = System.cmd("kill", ["-9", Integer.to_string(os_pid)])
    wait_until(fn -> Port.info(port) == nil end)
    :sys.resume(worker)

    assert Task.await(task, 60_000) == {:ok, source}
  end

  test "a bare interpreter name is looked up on PATH, as System.cmd/3 did" do
    path = System.get_env("PATH")
    System.put_env("PATH", Path.dirname(@python) <> ":" <> path)

    try do
      assert {:ok, _} = P.compile(relu(), lowering: :native, python: "python")
    after
      System.put_env("PATH", path)
    end
  end

  test "a stuck request blocks only its own caller" do
    # The pool always has room for at least two workers.
    assert {:ok, source} = P.compile(relu(), lowering: :native)
    stuck = next_worker()

    :sys.suspend(stuck)
    blocked = Task.async(fn -> P.compile(relu(), lowering: :native) end)
    wait_until(fn -> elem(Process.info(stuck, :message_queue_len), 1) >= 1 end)

    # The stuck worker is checked out, so this request gets another one.
    assert P.compile(relu(), lowering: :native) == {:ok, source}

    :sys.resume(stuck)
    assert Task.await(blocked, 60_000) == {:ok, source}
  end

  test "a request abandoned before it starts leaves the worker's Python process alone" do
    assert {:ok, source} = P.compile(relu(), lowering: :native)
    worker = next_worker()
    port = worker_port()

    :sys.suspend(worker)
    caller = spawn(fn -> P.compile(relu(), lowering: :native) end)
    wait_until(fn -> elem(Process.info(worker, :message_queue_len), 1) >= 1 end)
    Process.exit(caller, :kill)
    :sys.resume(worker)

    # The worker drops the request without sending it, and is reused.
    assert :sys.get_state(worker).port == port
    assert P.compile(relu(), lowering: :native) == {:ok, source}
    assert worker_port() == port
  end

  test "a request abandoned mid-work stops its Python process, and the worker is reused" do
    dir = site_dir()
    busy = Path.join(dir, "busy")

    # compile_source records the process ID and log, then works for ten minutes.
    File.write!(Path.join(dir, "sitecustomize.py"), """
    import os
    import sys
    import time
    import tensorloom.compiler


    def compile_source(*args):
        with open(#{inspect(busy)}, "w") as f:
            f.write(f"{os.getpid()} {sys.argv[1]}")
        time.sleep(600)


    tensorloom.compiler.compile_source = compile_source
    """)

    python = interpreter(~s|export PYTHONPATH="#{dir}:$PYTHONPATH"|)
    caller = spawn(fn -> P.compile(relu(), lowering: :native, python: python) end)
    wait_until(fn -> File.read(busy) |> elem(1) |> to_string() =~ " " end, 2_000)
    [os_pid, log] = busy |> File.read!() |> String.split(" ", parts: 2)
    assert os_alive?(os_pid)

    %{workers: workers} = :sys.get_state(Tensorloom.PythonWorker)
    {worker, _} = Enum.find(workers, fn {_, info} -> info.python == python end)
    Process.exit(caller, :kill)

    # The worker kills the Python process, cleans up and is idle again.
    assert %{port: nil, log: nil} = :sys.get_state(worker)
    wait_until(fn -> not os_alive?(os_pid) end)
    refute File.exists?(Path.dirname(log))
    assert worker in Map.get(:sys.get_state(Tensorloom.PythonWorker).idle, python, [])
    assert Process.alive?(worker)
  end

  test "output on standard output never reaches the protocol" do
    # A fresh worker's first request carries what the process printed while
    # starting, as each one-shot command did.
    python = interpreter("echo 'printed on standard output by a wrapper'")
    {message, 2} = one_shot("export", failing_export(), python)
    assert message =~ "printed on standard output by a wrapper"

    assert export(failing_export(), python: python) ==
             {:error, [%{op: "compile", code: "backend-error", message: message}]}

    assert {:ok, source} = P.compile(relu(), lowering: :native, python: python)
    refute source =~ "printed on standard output"
  end

  test "a Python worker's log is in a new directory only this OS user can enter" do
    assert {:ok, _} = P.compile(relu(), lowering: :native)
    log = :sys.get_state(next_worker()).log
    assert %File.Stat{type: :directory, mode: mode} = File.stat!(Path.dirname(log))
    assert Bitwise.band(mode, 0o777) == 0o700
  end

  defp site_dir do
    dir = Path.join(System.tmp_dir!(), "tensorloom-site-#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)
    dir
  end

  defp os_alive?(os_pid),
    do: match?({_, 0}, System.cmd("kill", ["-0", os_pid], stderr_to_stdout: true))

  defp wait_until(ready, tries \\ 200) when tries > 0 do
    unless ready.() do
      Process.sleep(25)
      wait_until(ready, tries - 1)
    end
  end
end
