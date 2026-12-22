defmodule Tensorloom.MatrixShape do
  @moduledoc false
  defstruct [:rows, :cols]
end

defmodule Tensorloom.AttributeLaw.Addition do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.Subtraction do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.NoRounding do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.FloorRounding do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.TruncRounding do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.ScaledOperation do
  @moduledoc false
  defstruct [:arithmetic, :alpha]
end

defmodule Tensorloom.AttributeLaw.Scaled do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.AttributeLaw.Rounded do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.AttributeLaw.InPlace do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.AttributeLaw.InPlaceFalse do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.InPlaceTrue do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.InPlaceZero do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.InPlaceOne do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.InPlaceTwo do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.RootRegion do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.CallRegion do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.AttributeLaw.AttributeProbe do
  @moduledoc false
  defstruct [:attribute, :placement]
end

defmodule Tensorloom.AttributeLaw.IgnoreAlpha do
  @moduledoc false
  defstruct []
end

# TL-05. The law domains the graph and shape laws quantify over, and the
# observations their adapters return. Each is bound to its LawSpec type under
# :native-bindings in lawspec.edn.
defmodule Tensorloom.ShapeLaw.Rows do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.Columns do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.FlatAxis do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.Transposed do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.RowVector do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.ColumnVector do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.ShapeLaw.InferredRows do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Relu do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Neg do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Identity do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Add do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Mul do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Maximum do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Elementwise do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.GraphLaw.Combine do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.GraphLaw.Parameter do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.GraphLaw.AliasedParameter do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.GraphLaw.Nested do
  @moduledoc false
  defstruct [:value]
end

defmodule Tensorloom.GraphLaw.Last do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Pair do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Keyed do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.NoProvenance do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.Located do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.LocatedAndStacked do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.AllOperations do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.FinalOperation do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.DropProvenance do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.SplitSharedParameter do
  @moduledoc false
  defstruct []
end

defmodule Tensorloom.GraphLaw.GraphSpec do
  @moduledoc false
  defstruct [:width, :head, :rest, :result, :provenance]
end

defmodule Tensorloom.GraphLaw.Codec do
  @moduledoc false
  defstruct [:decoded, :encoded, :re_encoded]
end

defmodule Tensorloom.GraphLaw.RewriteCase do
  @moduledoc false
  defstruct [:graph, :selection]
end

defmodule Tensorloom.GraphLaw.Rewriting do
  @moduledoc false
  defstruct [
    :result_type,
    :rewritten_result_type,
    :state,
    :rewritten_state,
    :expanded,
    :expanded_again
  ]
end

defmodule Tensorloom.GraphLaw.ResolutionCase do
  @moduledoc false
  defstruct [:graph, :outer, :inner]
end

defmodule Tensorloom.GraphLaw.Resolution do
  @moduledoc false
  defstruct [:outer_first, :inner_first, :routers_left]
end

defmodule Tensorloom.LawAdapters do
  @moduledoc "Native bindings exercise public graph APIs; exact reference functions live in LawSpec (ref:DEC-contract-names)."
  alias Tensorloom, as: P
  alias Tensorloom.GraphLaw, as: G
  alias Tensorloom.Shape, as: S
  alias Tensorloom.ShapeLaw, as: H

  def broadcast_extent(a, b) do
    try do
      hd(S.broadcast([a], [b]))
    catch
      {:shape, _} -> -1
    end
  end

  def transpose_shape(%{rows: r, cols: c}), do: S.transpose([r, c], 0, 1)
  def matmul_shape(%{rows: r, cols: c}, n), do: S.matmul([r, c], [c, n])

  def reshape_shape(%{rows: r, cols: c} = s, target),
    do: S.reshape([r, c], reshape_target(s, target))

  def concatenate_shape(%{rows: r, cols: c}, n), do: S.cat([[r, c], [r, n]], 1)
  def reduce_shape(%{rows: r, cols: c}), do: S.reduce([r, c], 1)

  def slice_shape(%{rows: r, cols: c}, axis, start, stop),
    do: S.slice([r, c], axis_index(axis), start, stop)

  # The target shape the law asked for. Each one holds the element count, so
  # reshape accepts every one of them (TL-05).
  defp reshape_target(%{rows: r, cols: c}, %H.FlatAxis{}), do: [r * c]
  defp reshape_target(%{rows: r, cols: c}, %H.Transposed{}), do: [c, r]
  defp reshape_target(%{rows: r, cols: c}, %H.RowVector{}), do: [1, r * c]
  defp reshape_target(%{rows: r, cols: c}, %H.ColumnVector{}), do: [r * c, 1]
  defp reshape_target(%{cols: c}, %H.InferredRows{}), do: [-1, c]

  defp axis_index(%H.Rows{}), do: 0
  defp axis_index(%H.Columns{}), do: 1

  # TL-05. The graph a GraphSpec describes: one tensor input, at most one
  # shared parameter with one alias of it, the chain of steps over those
  # values, the result the description asks for, and its metadata. The law
  # owns every comparison over what these adapters return.
  @input "x"
  @parameter "w0"
  @aliased "w1"
  @copy "w2"
  @source %{"path" => "example", "line" => 4}
  @stack ["module", "forward"]

  defp build(%G.GraphSpec{width: width} = spec) do
    ops = graph_ops(spec, width, @input)
    state = graph_state(spec, width)

    [P.input(@input, P.tensor([width]))]
    |> P.graph(ops, graph_result(spec, List.last(ops)["id"], @input), state)
    |> with_provenance(spec.provenance)
  end

  defp steps_of(%G.GraphSpec{head: head, rest: rest}), do: [head | rest]

  defp graph_ops(spec, width, input) do
    steps_of(spec)
    |> Enum.with_index()
    |> Enum.map(fn {step, index} ->
      previous = if index == 0, do: P.ref(input), else: P.ref("s#{index - 1}")
      step_op(step, "s#{index}", previous, width, input)
    end)
  end

  defp step_op(%G.Elementwise{value: operation}, id, previous, _width, _input),
    do: P.op(id, unary_name(operation), [previous])

  defp step_op(%G.Combine{value: operation}, id, previous, _width, input),
    do: P.op(id, binary_name(operation), [previous, P.ref(input)])

  defp step_op(%G.Parameter{value: operation}, id, previous, _width, _input),
    do: P.op(id, binary_name(operation), [previous, P.ref(@parameter)])

  defp step_op(%G.AliasedParameter{value: operation}, id, previous, _width, _input),
    do: P.op(id, binary_name(operation), [previous, P.ref(@aliased)])

  defp step_op(%G.Nested{value: operation}, id, previous, width, _input),
    do:
      P.op(id, "call", [previous], %{}, %{
        "body" =>
          P.graph(
            [P.input("v", P.tensor([width]))],
            [P.op("r", unary_name(operation), [P.ref("v")])],
            P.ref("r")
          )
      })

  defp unary_name(%G.Relu{}), do: "relu"
  defp unary_name(%G.Neg{}), do: "neg"
  defp unary_name(%G.Identity{}), do: "identity"

  defp binary_name(%G.Add{}), do: "add"
  defp binary_name(%G.Mul{}), do: "mul"
  defp binary_name(%G.Maximum{}), do: "maximum"

  defp unary_operation("relu"), do: %G.Relu{}
  defp unary_operation("neg"), do: %G.Neg{}
  defp unary_operation("identity"), do: %G.Identity{}

  defp binary_operation("add"), do: %G.Add{}
  defp binary_operation("mul"), do: %G.Mul{}
  defp binary_operation("maximum"), do: %G.Maximum{}

  # The shared parameter, and the alias that is the same parameter, exist when
  # a step reads them (ref:DEC-state).
  defp graph_state(spec, width) do
    steps = steps_of(spec)

    cond do
      Enum.any?(steps, &match?(%G.AliasedParameter{}, &1)) ->
        [
          parameter(width),
          %{
            "id" => @aliased,
            "kind" => "parameter",
            "type" => P.tensor([width]),
            "alias" => @parameter
          }
        ]

      Enum.any?(steps, &match?(%G.Parameter{}, &1)) ->
        [parameter(width)]

      true ->
        []
    end
  end

  defp parameter(width),
    do: %{
      "id" => @parameter,
      "kind" => "parameter",
      "type" => P.tensor([width]),
      "data" => List.duplicate(0.5, width)
    }

  defp graph_result(%G.GraphSpec{result: %G.Last{}}, last, _input), do: P.ref(last)

  defp graph_result(%G.GraphSpec{result: %G.Pair{}}, last, input),
    do: %{"tuple" => [P.ref(input), P.ref(last)]}

  defp graph_result(%G.GraphSpec{result: %G.Keyed{}}, last, input),
    do: %{"dict" => %{"input" => P.ref(input), "value" => P.ref(last)}}

  defp with_provenance(graph, %G.NoProvenance{}), do: graph
  defp with_provenance(graph, %G.Located{}), do: Map.put(graph, "source", @source)

  defp with_provenance(graph, %G.LocatedAndStacked{}),
    do: graph |> Map.put("source", @source) |> Map.put("stack", @stack)

  # The description a graph carries, read back from the graph itself.
  defp read_back(graph) do
    steps = Enum.map(graph["ops"], &read_step/1)

    %G.GraphSpec{
      width: hd(hd(graph["inputs"])["type"]["shape"]),
      head: hd(steps),
      rest: tl(steps),
      result: read_result(graph["result"]),
      provenance: read_provenance(graph)
    }
  end

  defp read_step(%{"op" => "call", "regions" => %{"body" => body}}),
    do: %G.Nested{value: unary_operation(hd(body["ops"])["op"])}

  defp read_step(%{"op" => name, "args" => [_]}),
    do: %G.Elementwise{value: unary_operation(name)}

  defp read_step(%{"op" => name, "args" => [_, %{"ref" => second}]}) do
    operation = binary_operation(name)

    case second do
      @input -> %G.Combine{value: operation}
      @parameter -> %G.Parameter{value: operation}
      @aliased -> %G.AliasedParameter{value: operation}
    end
  end

  defp read_result(%{"tuple" => _}), do: %G.Pair{}
  defp read_result(%{"dict" => _}), do: %G.Keyed{}
  defp read_result(%{"ref" => _}), do: %G.Last{}

  defp read_provenance(graph) do
    case {Map.has_key?(graph, "source"), Map.has_key?(graph, "stack")} do
      {true, true} -> %G.LocatedAndStacked{}
      {true, false} -> %G.Located{}
      _ -> %G.NoProvenance{}
    end
  end

  # The versioned JSON round trip. decode is an argument so that a defect can
  # replace that call alone.
  def codec(spec), do: codec_pipeline(spec, &P.decode/1)

  defp codec_pipeline(spec, decode) do
    graph = build(spec)
    {:ok, encoded} = P.encode(graph)
    {:ok, decoded} = decode.(encoded)
    {:ok, re_encoded} = P.encode(decoded)

    %G.Codec{decoded: read_back(decoded), encoded: encoded, re_encoded: re_encoded}
  end

  # Collapse, then expand, then expand again. The two expansions are separate
  # arguments, so a defect replaces one of them and not both.
  def rewrites(subject), do: rewrite_pipeline(subject, &P.expand/1, &P.expand/1)

  defp rewrite_pipeline(%G.RewriteCase{graph: spec, selection: selection}, expand, again) do
    graph = build(spec)
    {:ok, base} = P.infer(graph)
    {:ok, collapsed} = P.collapse(graph, selected_ids(graph, selection))
    {:ok, expanded} = expand.(collapsed)
    {:ok, expanded_again} = again.(expanded)
    {:ok, rewritten} = P.infer(expanded)
    {:ok, expanded_json} = P.encode(expanded)
    {:ok, again_json} = P.encode(expanded_again)

    %G.Rewriting{
      result_type: type_text(base.result),
      rewritten_result_type: type_text(rewritten.result),
      state: state_identity(graph),
      rewritten_state: state_identity(expanded),
      expanded: expanded_json,
      expanded_again: again_json
    }
  end

  defp selected_ids(graph, %G.AllOperations{}), do: Enum.map(graph["ops"], & &1["id"])
  defp selected_ids(graph, %G.FinalOperation{}), do: [List.last(graph["ops"])["id"]]

  defp type_text(type), do: IO.iodata_to_binary(Tensorloom.JSON.encode(type))

  # One entry per state binding: its ID, its kind, the binding it aliases and
  # whether the graph still references it.
  defp state_identity(graph) do
    referenced = graph |> Tensorloom.Rewrite.refs() |> MapSet.new()

    (graph["state"] || [])
    |> Enum.map(
      &Enum.join(
        [
          &1["id"],
          &1["kind"],
          &1["alias"] || "-",
          to_string(MapSet.member?(referenced, &1["id"]))
        ],
        "|"
      )
    )
    |> Enum.sort()
  end

  # Two routers over the described graph: the true region runs its chain and
  # the false region passes the value through, so each decision is observable
  # (ref:DEC-control).
  def resolve_independent(%G.ResolutionCase{graph: spec, outer: outer, inner: inner}) do
    graph = routed(spec)
    {:ok, inner_first} = resolve_in_order(graph, [{"r1", inner}, {"r2", outer}])
    {:ok, outer_first} = resolve_in_order(graph, [{"r2", outer}, {"r1", inner}])
    {:ok, inner_json} = P.encode(inner_first)
    {:ok, outer_json} = P.encode(outer_first)

    %G.Resolution{
      outer_first: outer_json,
      inner_first: inner_json,
      routers_left: routers_left(outer_first)
    }
  end

  defp routed(%G.GraphSpec{width: width} = spec) do
    state = graph_state(spec, width)
    captured = Enum.map(state, &P.ref(&1["id"]))
    regions = %{"true" => chain_region(spec, width, state), "false" => pass_region(width, state)}

    ops = [
      P.op("r1", "branch", [P.ref("p"), P.ref(@input)] ++ captured, %{}, regions),
      P.op("r2", "branch", [P.ref("p"), P.ref("r1")] ++ captured, %{}, regions)
    ]

    P.graph(
      [P.input(@input, P.tensor([width])), P.input("p", P.scalar())],
      ops,
      graph_result(spec, "r2", @input),
      state
    )
  end

  defp chain_region(spec, width, state) do
    ops = graph_ops(spec, width, "v")
    P.graph(region_inputs(width, state), ops, P.ref(List.last(ops)["id"]))
  end

  defp pass_region(width, state),
    do:
      P.graph(
        region_inputs(width, state),
        [P.op("same", "identity", [P.ref("v")])],
        P.ref("same")
      )

  # A region reaches the parameter only through the enclosing operation's
  # arguments, so each binding the chain reads is a region input.
  defp region_inputs(width, state),
    do: [P.input("v", P.tensor([width]))] ++ Enum.map(state, &P.input(&1["id"], &1["type"]))

  defp resolve_in_order(graph, decisions),
    do:
      Enum.reduce(decisions, {:ok, graph}, fn {router, choice}, {:ok, current} ->
        P.resolve(current, %{router => choice})
      end)

  defp routers_left(graph),
    do:
      Enum.reduce(graph["ops"], 0, fn op, total ->
        regions = Enum.reduce(op["regions"] || %{}, 0, &(&2 + routers_left(elem(&1, 1))))
        total + if(op["op"] == "branch", do: 1, else: 0) + regions
      end)

  # TL-05 mutations (CLAUDE.md order of work, step 5). Each defect replaces one
  # call of the pipeline its law exercises, and leaves a valid graph behind.

  # DropProvenance: a codec that loses the graph's metadata.
  def mutant_codec(%G.DropProvenance{}, spec), do: codec_pipeline(spec, &without_provenance/1)

  defp without_provenance(json) do
    with {:ok, graph} <- P.decode(json), do: {:ok, Map.drop(graph, ["source", "stack"])}
  end

  # SplitSharedParameter: an expansion that points one use of the shared
  # parameter at a second parameter holding a copy of its data. A rewrite
  # cannot create a second parameter that way (ref:DEC-state).
  def mutant_rewrites(%G.SplitSharedParameter{}, subject),
    do: rewrite_pipeline(subject, &splitting_parameter/1, &P.expand/1)

  defp splitting_parameter(graph) do
    with {:ok, expanded} <- P.expand(graph), do: {:ok, split_parameter(expanded)}
  end

  defp split_parameter(graph) do
    copy = graph["state"] |> Enum.find(&(&1["id"] == @parameter)) |> Map.put("id", @copy)
    {ops, _renamed} = rename_once(graph["ops"], @parameter, @copy, false)
    graph |> Map.put("state", graph["state"] ++ [copy]) |> Map.put("ops", ops)
  end

  defp rename_once(value, _from, _to, true), do: {value, true}

  defp rename_once(%{"ref" => id} = value, from, to, false),
    do: if(id == from, do: {P.ref(to), true}, else: {value, false})

  defp rename_once(value, from, to, done) when is_map(value) do
    Enum.reduce(value, {%{}, done}, fn {key, inner}, {built, seen} ->
      {inner, seen} = rename_once(inner, from, to, seen)
      {Map.put(built, key, inner), seen}
    end)
  end

  defp rename_once(value, from, to, done) when is_list(value),
    do: Enum.map_reduce(value, done, &rename_once(&1, from, to, &2))

  defp rename_once(value, _from, _to, done), do: {value, done}

  def permutation(xs, order) do
    xs
    |> Tensorloom.Topology.swap(order)
    |> Tensorloom.Topology.swap(Tensorloom.Topology.inverse(order))
  end

  def join(a, b) do
    Tensorloom.Topology.join("joined", "sub", [P.literal(a), P.literal(b)])["args"]
    |> Enum.map(& &1["lit"])
  end

  alias Tensorloom.AttributeLaw, as: A

  # TL-75. The outcome of validating the probe's graph, as the law states it.
  def validate_attribute(probe), do: attribute_outcome(probe, &P.validate/1)

  # The pipeline above with validation replaced by a defective wrapper.
  def mutant_validate_attribute(%A.IgnoreAlpha{}, probe),
    do: attribute_outcome(probe, &ignoring_alpha/1)

  # IgnoreAlpha: validation that ignores alpha on add and sub, at any depth.
  defp ignoring_alpha(graph), do: P.validate(without_alpha(graph))

  defp without_alpha(graph) do
    Map.update!(graph, "ops", fn ops ->
      Enum.map(ops, fn op ->
        op = Map.update(op, "regions", %{}, &Map.new(&1, fn {k, r} -> {k, without_alpha(r)} end))

        if op["op"] in ["add", "sub"],
          do: Map.update(op, "attrs", %{}, &Map.delete(&1, "alpha")),
          else: op
      end)
    end)
  end

  defp attribute_outcome(%A.AttributeProbe{attribute: attribute, placement: placement}, validate) do
    case validate.(attribute_graph(attribute, placement)) do
      {:ok, _} -> "accepted"
      {:error, [%{op: op, code: code} | _]} -> "refused:#{op}:#{code}"
    end
  end

  defp attribute_op(%A.Scaled{value: %A.ScaledOperation{arithmetic: arithmetic, alpha: alpha}}) do
    name = if match?(%A.Addition{}, arithmetic), do: "add", else: "sub"
    {name, 2, %{"alpha" => alpha}}
  end

  defp attribute_op(%A.Rounded{value: rounding}) do
    mode =
      case rounding do
        %A.NoRounding{} -> nil
        %A.FloorRounding{} -> "floor"
        %A.TruncRounding{} -> "trunc"
      end

    {"div", 2, %{"rounding_mode" => mode}}
  end

  defp attribute_op(%A.InPlace{value: setting}) do
    inplace =
      case setting do
        %A.InPlaceFalse{} -> false
        %A.InPlaceTrue{} -> true
        %A.InPlaceZero{} -> 0
        %A.InPlaceOne{} -> 1
        %A.InPlaceTwo{} -> 2
      end

    {"relu", 1, %{"inplace" => inplace}}
  end

  defp attribute_graph(attribute, placement) do
    {name, arity, attrs} = attribute_op(attribute)
    t = P.tensor([2, 3])
    inputs = [P.input("a", t), P.input("b", t)]
    y = P.op("y", name, Enum.take([P.ref("a"), P.ref("b")], arity), attrs)

    case placement do
      %A.RootRegion{} ->
        P.graph(inputs, [y], P.ref("y"))

      %A.CallRegion{} ->
        body = P.graph(inputs, [y], P.ref("y"))
        call = P.op("c", "call", [P.ref("a"), P.ref("b")], %{}, %{"body" => body})
        P.graph(inputs, [call], P.ref("c"))
    end
  end

  def resolve_independent(a, b) do
    t = P.tensor([2])
    body = P.graph([P.input("v", t)], [], P.ref("v"))
    inputs = [P.input("x", t), P.input("p", P.scalar())]
    rs = %{"true" => body, "false" => body}

    graph =
      P.graph(
        inputs,
        [
          P.op("r1", "branch", [P.ref("p"), P.ref("x")], %{}, rs),
          P.op("r2", "branch", [P.ref("p"), P.ref("r1")], %{}, rs)
        ],
        P.ref("r2")
      )

    {:ok, left} = P.resolve(graph, %{"r1" => a})
    {:ok, left} = P.resolve(left, %{"r2" => b})
    {:ok, right} = P.resolve(graph, %{"r2" => b})
    {:ok, right} = P.resolve(right, %{"r1" => a})
    left == right
  end
end
