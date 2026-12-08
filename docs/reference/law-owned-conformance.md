---
id: tensorloom.law.owned.conformance
kind: reference
title: LawSpec ownership of compiler conformance
---
# LawSpec ownership of compiler conformance

All former handwritten Python conformance cases are represented by
`python/laws/conformance.lawspec`. LawSpec owns the finite case domain, examples,
assertions, numeric tolerance, nonfinite behavior, generated shape requests and
mutation rejection. Generated pytest/Hypothesis files are execution artifacts;
there is no separate handwritten pytest suite. See ref:DEC-law-owned-conformance.
Numeric tolerance and nonfinite behavior live in the shared unit
`laws/tolerance.lawspec`, which the conformance unit imports
(ref:DEC-tolerance-policy).

The Elixir frontend uses `lawspec.edn`; the independently built Python backend
uses `python/lawspec.edn`. Both manifests compile `laws/tolerance.lawspec`, so
the comparator and its laws run in both components. Both run through `npm run verify` using the pinned
published LawSpec 0.31.0 release (ref:DEC-build-artifacts). Generated artifacts
are ignored and recreated locally. Native
bindings return typed `Observation` values containing every output/gradient/state
sample and exact structure, identity or diagnostic facts. Python adapters do not
assert conformance, invoke pytest, or return a cached success flag. The native
PyTorch oracle is assumed; its fidelity is tested by independently known shape
examples and deliberately defective implementations, not claimed as a proof.

| Former pytest family | LawSpec execution-case constructors |
| --- | --- |
| Seven layer families × two dtypes × two lowerings | `ModuleExecution (KernelCase ...)` |
| Residual/shared weights and fan-out aliases | `SharedExecution` |
| BatchNorm updates, eval and state_dict reload | `BatchState` |
| RNN/GRU/LSTM transitions and gradients | `CellExecution` |
| Embedding gradients and invalid indices | `EmbeddingExecution` |
| Boolean, additive, causal and fully masked attention | `AttentionExecution` |
| Deterministic dropout, gradients and eval identity | `DropoutExecution` |
| Large logits, empty axes, NaN and infinities | `SoftmaxBoundaries` |
| Branches, resolutions, fixed loops, budgets and exclusivity | `ControlExecution` |
| Collapse/expand, shared state and invalid selections | `CollapseExecution` |
| Dynamic saved exports and export capture/JSON/compile | `SavedExport`, `CapturedExport` |
| Capture failures and input guards | Four `RejectedExecution` alternatives |
| Recurrent sequence composition | `SequenceExecution` |
| Ten inspected expansions, stability, gradients and eval | `ExpandedExecution` |
| Saved and captured structured conditionals, saved recurrence | `SavedConditional`, `CapturedConditional`, `SavedRecurrence` |
| Export capture of BatchNorm, embedding and pooling | `ImportedExecution` |
| Named axes and frozen/nonpersistent state | `NamedAxes`, `FrozenState` |
| Four deliberately faulty implementations | The finite `Mutation` domain and its rejection law |
| None: added for core-ATen capture (ref:DEC-core-aten-capture) | `CoreAtenExecution (CoreAtenCase ...)`: the module-captured models above, in eval mode or without buffer mutation, run through capture method `core_aten`; one module that differs between training and eval; five models of shapes those do not reach (structured, dynamic and passed-through inputs, a nested conditional, BatchNorm feeding another module); five models the method must refuse |
| None: added for core-ATen capture | The finite `CaptureModel` domain and its structure law; the finite `CaptureDefect` domain, its witnesses and its two mutation laws |
| None: added for keyword refusal (TL-75) | `AlphaCapture (AlphaCase ...)`: `add` and `sub` with `alpha` through each capture method, refused unless `alpha` is 1; three `RejectedExecution` alternatives for FX `div` with a `rounding_mode` and `relu` with `inplace=True` and `inplace=1`; the `DropAlpha` mutation and the law that a mutant whose witness is a refusal runs to completion |
| Previous 156-request shape/dtype batch | 156 explicit LawSpec example rows, six regression rows and generated bounded `ShapeCase` inputs |

The finite `ConformanceCase` domain contains **220 cases**: 114 from the former
suite, 91 for core-ATen capture and 15 for keyword refusal (TL-75). The 114 separate the four
capture/input rejections that were formerly combined into two pytest cases.
Together with the four negative controls and the previous aggregate shape test,
they preserve the behavior of the former 117-case suite. Cases with several
observations, such as the three softmax boundaries or successive BatchNorm
updates, retain all of those observations. Expanded sequence execution and
inspected expansion gradients are included.

`closeSample` and `closeSamples` (in `laws/tolerance.lawspec`) and `closeTensor`,
`closeTensors` and `equivalent` (in the conformance unit) are checked LawSpec
definitions. Finite values cross as exact rationals; NaN and signed infinities
are separate constructors, and both signed zeros are the rational 0. Each
comparison names an engine and a level: `comparisonFor` gives every
`ConformanceCase` the engine of its lowering (the expanded lowering when the case
has none) and the WholeModel level. `toleranceTable` maps dtype, engine and level
to relative and absolute tolerances, measured against the reference, which is the
second argument. Integer and boolean rows are exact, and a key with no row admits
nothing. Two coverage laws require every execution case and every mutation to be
judged under rows that exist, so a mis-tagged case cannot pass the mutation law
vacuously. Length, shape, dtype and result structure are checked so empty or
truncated observations cannot satisfy conformance. Sequence iteration checks
every element, rather than sampling tensor entries.

Shape ranks are bounded by four, source extents by eight, and target extents by
minus one through eight. These restrictions are part of the LawSpec type, so
mandatory boundaries and shrinking cannot introduce unbounded allocations.
Shape requests include intentional incompatibilities whose expected outcome is
rejection. The native Hypothesis generator constructs valid requests directly,
independently of the compiler; generator exhaustion would be incomplete evidence.

No LawSpec compiler delta is required for this suite. The initial recursive
comparator hit Python's host recursion limit on convolution-sized lists. The
existing `prelude.any` lowering provides finite element iteration; comparing
lengths and rejecting any differing element expresses full comparison without
that recursion. A general improvement to stack-safe structural recursion in the
Python dynamic-definition fallback would make the original recursive spelling
usable at larger sizes. A `prelude.all` convenience alias would be ergonomic;
it is not needed for the contract. The original assessment left the sibling
checkout unchanged; normal installation now uses the published release.

The inspected sources establish the tool boundary: ref:lawspec-native-bindings
and ref:lawspec-harness cover in-process native adapters and executable checks;
ref:lawspec-iteration implements finite iteration. Ironframe owns resolved
service topology, environment bindings, deployment and integration attestations
(ref:ironframe-planes). LawTwin owns independently checked stand-ins for external
protocol dependencies (ref:lawtwin-planes). This compiler needs neither an
external protocol stand-in nor environment/deployment orchestration. They would
be relevant if a future compiler depended on a remote model service or required
real/twin deployment conformance; they do not solve a local comparison-loop
recursion limit.
