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
  alias Tensorloom.Shape, as: S

  def broadcast_extent(a, b) do
    try do
      hd(S.broadcast([a], [b]))
    catch
      {:shape, _} -> -1
    end
  end

  def transpose_shape(%{rows: r, cols: c}), do: S.transpose([r, c], 0, 1)
  def matmul_shape(%{rows: r, cols: c}, n), do: S.matmul([r, c], [c, n])
  def reshape_shape(%{rows: r, cols: c}), do: S.reshape([r, c], [r * c])
  def concatenate_shape(%{rows: r, cols: c}, n), do: S.cat([[r, c], [r, n]], 1)
  def reduce_shape(%{rows: r, cols: c}), do: S.reduce([r, c], 1)
  def slice_shape(%{rows: r, cols: c}, n), do: S.slice([r, c], 1, 0, n)

  defp g(n) do
    P.graph(
      [P.input("x", P.tensor([n]))],
      [P.op("a", "relu", [P.ref("x")]), P.op("b", "add", [P.ref("a"), P.ref("x")])],
      %{"tuple" => [P.ref("a"), P.ref("b")]}
    )
  end

  def codec(n) do
    graph = g(n)
    {:ok, json} = P.encode(graph)
    {:ok, roundtrip} = P.decode(json)
    graph == roundtrip
  end

  def rewrites(n) do
    graph = g(n)
    {:ok, c} = P.collapse(graph, ["a", "b"])
    {:ok, e} = P.expand(c)
    {:ok, again} = P.expand(e)
    {:ok, left} = P.infer(graph)
    {:ok, right} = P.infer(e)
    left.result == right.result and e == again
  end

  def permutation(xs) do
    perm = Enum.to_list(0..(length(xs) - 1)//1) |> Enum.reverse()

    xs
    |> Tensorloom.Topology.swap(perm)
    |> Tensorloom.Topology.swap(Tensorloom.Topology.inverse(perm))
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
