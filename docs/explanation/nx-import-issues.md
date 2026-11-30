---
id: tensorloom.nx-import-issues
kind: explanation
title: Issue backlog for importing published models into Elixir and Nx
---
# Backlog: arXiv ID to a running Nx model

Every item is filed as a GitHub issue: `TL-NN` is issue `#NN`. TL-56 was merged
into TL-39, and issue #56 is the index with the dependency waves.

**Goal.** Given an arXiv ID, produce an Nx model in Elixir that runs the paper's
published PyTorch weights, with evidence that it computes what PyTorch computes.

**In scope.** The forward pass of models `torch.export` can capture, for
inference and fine-tuning.

**Out of scope.** Reproducing a training run. Code that will not export (custom
autograd functions, hooks, native extensions). Papers with no published code
and weights.

## Conventions

- Work each item by the "Order of work" in `CLAUDE.md`. "Done" lists only what
  is specific to the item.
- **Passes** means: agrees with the PyTorch reference under the conformance
  law, on every lowering and engine the item covers.
- An assigned item pre-approves the changes its scope names.
- Label `decision`: propose the decision-record text and wait for approval
  before writing code.
- **verify** marks an external claim nobody has checked. Check it before
  relying on it. Unmarked claims about Nx and PyTorch were read from their
  `main` branches on 2026-11-30 (Nx 1.1.0), not from versions pinned here.

## Milestones

| Milestone | Items | Closes this gap |
| --- | --- | --- |
| M0 Groundwork | TL-01 to TL-05, TL-59 | No CI, no agent contract, weak graph laws |
| MN Numerical agreement | TL-52 to TL-55, TL-57, TL-58 | Tolerances are literals; nothing checks Nx or a user's machine |
| M1 Nx backend | TL-06 to TL-20 | Elixir has no numeric code |
| M2 Scale | TL-21 to TL-26, TL-61 | Weights inline in JSON; CPU Float32/64 only |
| M3 Capture breadth | TL-27 to TL-38 | A dozen module types, 81 ops, 37 ATen mappings |
| M4 Real models | TL-39 to TL-44, TL-64 | One MLP fixture |
| MA Axon target | TL-62, TL-63 | Nx output has no training API |
| M5 arXiv front door | TL-45 to TL-51 | Nothing maps a paper to a model |
| Deferred | TL-60 | No typespecs, no dialyzer |

Order: M0, then TL-23, TL-52 and TL-53, then M1. M3 can start once TL-27 is agreed
and runs in parallel with M1, checked on the PyTorch backend. M4 needs M1 to
M3. TL-62 can start once M1 is done; TL-63 follows TL-44. M5 needs M4.

## Decisions made (maintainer, 2026-11-30)

1. Capture at core-ATen level (TL-27).
2. Emit plain Nx first. An Axon model is the next target (TL-62, TL-63).
3. Nx sits beside PyTorch. PyTorch stays the reference, and the graph format
   stays backend-neutral so that other target languages can follow (TL-02).
4. Capture training mode as well as eval (TL-27).
5. Docker is the sandbox runtime (TL-46).
6. Paper code must run on the pinned PyTorch version (TL-46).
7. Compile by tracing the interpreter. Source emission is a fallback to be
   decided only if tracing fails (TL-19).
8. The runtime contract (TL-07), the tolerance policy (TL-53, TL-54) and the
   target models (TL-40 to TL-42, plus Qwen3-0.6B as TL-64) are approved.

---

## M0. Groundwork

### TL-01. Add CI

Depends: none · Labels: infra

- Workflow: `npm ci`, `mix local.hex --force`, `npm run setup`, the gates in
  `CLAUDE.md`, `npm run demo`.
- Cache `.venv`, `deps`, `_build`, `.ricestax`.
- `npm run verify` exit 2 (Canon review pending) is a distinct, non-failing
  status. Exit 1 fails the build.
- `scripts/verify.mjs` exits 1 both for a failed test and for a crashed Canon
  process. Report them apart. The pinned Canon CLI segfaults on untouched
  `main` under Node 22.23.5 in a Linux container; find out whether runners
  reproduce it.
- Make verify build the dev environment, or run `mix compile` first. Python
  calls Elixir through `mix run --no-compile` under dev, so it can test stale
  Elixir.
- Gate on `mix format --check-formatted`. LawSpec's generated Elixir tests pass
  it as emitted (checked 2026-11-30).
- Decide whether `lawspec fmt --check` is a gate. One committed law file fails it.
- Upload `artifacts/verification-summary.json`.
- Rewrite the "Gates" section of `CLAUDE.md` from the workflow.

Done: a pull request shows both case counts and fails on a deliberately broken
kernel.

### TL-02. Record the decision to add an Nx backend

Depends: none · Labels: decision, docs

`DEC-compiler` describes one backend. Record:

- Target Nx; the caller chooses the engine.
- Scope and non-goals as stated at the top of this file.
- The state contract of TL-07.
- PyTorch remains the numerical reference and a named trust boundary.
- Nx sits beside PyTorch; neither replaces the other.
- The graph format and registry stay backend-neutral. Nothing Nx-specific
  enters them, so a third target language can be added the same way.

Done: the decision exists and `graph_notation.txt` cites it.

### TL-03. Name the canonical repository

Depends: none · Labels: docs

The README says to clone `brain-fuel/tensorloom`. This checkout's remote has a
different owner.

Done: README and package metadata name one upstream, with a fork note if this
is a fork.

### TL-04. Write the law-first contributor document

Depends: none · Labels: process, docs

- Order: law and bounded domain, generate, adapter, implementation, a mutation
  the law rejects.
- Adapter rules as in `CLAUDE.md`.
- A new law declaration or type needs a binding under `:native-bindings` in
  its manifest.

Done: the document exists, `CLAUDE.md` "Order of work" points to it, and TL-05
is the first change made under it.

### TL-05. Move the verdict out of the Elixir graph-law adapters

Depends: TL-04 · Labels: laws, elixir

`codec/1`, `rewrites/1` and `resolve_independent/2` in
`lib/tensorloom/law_adapters.ex` compute a boolean that `laws/graphs.lawspec`
only checks is true. They run over one two-op graph varied by a width of 0 to 8,
under law titles that claim JSON identity and rewrite stability in general.

- Give LawSpec a bounded graph description and a generator over ops, arity,
  tuples and regions.
- Adapters return the decoded graph, the inferred result type and the expanded
  graph. The law compares them.
- Keep the present cases as example rows.
- Mutations: a codec that drops metadata; an expand that renames a shared
  state reference.

Done: no adapter in that file returns a verdict; both mutations are rejected.

### TL-59. Finish `CLAUDE.md`

Depends: TL-01, TL-04 · Labels: process, docs

- Retire each provisional section with the item that ends it: "Gates" with
  TL-01, "Order of work" with TL-04.
- Commit the cloud setup script. It exists only in the maintainer's personal
  cloud environment today. It installs the toolchain pinned in
  `.tool-versions`, needs `repo.hex.pm` and `builds.hex.pm` allowed, and must
  name a CA bundle for Hex (`HEX_CACERTS_PATH`): without one, `mix deps.get`
  fails on a fresh container with "Unknown CA".
- A hook or rule that loads the LawSpec prelude.
- Path-scoped `.claude/rules/` files, only where the always-on text would
  otherwise grow.
- Decide whether Canon parses `CLAUDE.md` or ignores it as it ignores the README.
- Replace TL IDs with issue links as items are cut.

Done: no provisional note remains, and every gate command has been executed by
its author.

---

## MN. Numerical agreement

Two frameworks do not give byte-identical floats: reduction order, fused
multiply-add and library functions such as `exp` all differ. "The same output"
is therefore a stated relation, tested as
`for all x in a bounded domain: close(target(x), reference(x))`. The
comparator, the bound and the domain each need their own check.

Today `python/laws/conformance.lawspec` has `closeSample`
(`|a - b| <= atol + rtol * |b|`), with Float32 at 2e-5 / 2e-6 and Float64 at
1e-9 / 1e-10 as literals inside `closeTensor`. Integers and booleans compare
exactly, NaN equals NaN, infinities match by sign, and length, shape and dtype
are compared. Numeric inputs are seeded fixtures.

### TL-52. Make the tolerance policy a named, checked table

Depends: none · Labels: laws, numerics

- A LawSpec table keyed by dtype, engine and level (single op or whole model),
  giving `rtol` and `atol`. `closeTensor` reads it.
- Engines are named: PyTorch native, PyTorch expanded, each Nx lowering on
  each Nx backend. An engine with no row cannot pass.
- Comparator properties over generated finite values:
  - `close(b, b)` holds.
  - `close(b + d, b)` holds exactly when `|d| <= atol + rtol * |b|`.
  - A finite value is never close to NaN or an infinity.
- The relation is measured against the reference argument and is not
  symmetric. Fix which side is the reference everywhere.
- Decide and record whether `-0.0` is close to `+0.0`.
- Values cross runtimes exactly: rationals or raw bytes, never a decimal
  string that can round.

Done: no tolerance literal remains outside the table, and the comparator
properties run in both components.

### TL-53. Negative controls for tolerance tightness

Depends: TL-52 · Labels: laws, numerics

A passing test shows the error is under the bound, not that the bound means
anything.

- Mutation: a kernel wrapped to add a fixed multiple of the tolerance to one
  output element. The law must reject it, per dtype and engine row.
- The model-level form of this mutation belongs to TL-39, which owns the
  whole-model law.
- Headroom report on every run: per op, dtype and engine, the largest observed
  error as a fraction of its bound.
- Ratchet: a row whose bound exceeds the largest observed error by more than a
  stated factor is tightened or justified in the table.

Done: loosening any row by the stated factor makes a mutation pass, which
fails the suite.

### TL-54. Classify each operation as exact, rounding-bounded or tolerance-bounded

Depends: TL-52 · Labels: laws, numerics, ops

One tolerance for every op hides bugs: an off-by-one in an index can sit inside
a relative tolerance when neighbouring values are similar.

Add a `numeric` field to each entry in `priv/operations.json`:

- **exact:** bit-identical. Integer and boolean ops, reshape, permute, slice,
  select, gather, concatenation, `where`, comparisons, casts, `abs`, `neg`.
- **rounding-bounded:** single correctly rounded operations, compared in units
  in the last place with a small stated bound: add, subtract, multiply,
  divide, `sqrt`. Any non-zero observation is recorded.
- **tolerance-bounded:** results that depend on evaluation order or a library
  approximation: reductions, `matmul`, convolution, `exp`, `log`, `tanh`,
  `sigmoid`, `pow`, softmax, normalisations.

`relu`, `maximum` and `minimum` start as exact; signed zeros and NaN
propagation may force a documented exception. Start strict and relax a class
only with a recorded observation.

Done: every entry has the field, the law picks its comparator from it, and an
off-by-one mutation in `gather` is rejected on near-constant inputs.

### TL-55. Bounded numeric input domains and generated inputs

Depends: TL-52 · Labels: laws, numerics

A relative tolerance is meaningless where an op is ill-conditioned:
cancellation, division near zero, `exp` near overflow.

- Each tolerance-bounded op declares its tested domain as a LawSpec
  refinement: value range per dtype and exclusions around singular points.
- Generators draw from it and always include boundary examples: both zeros,
  extreme magnitudes in range, subnormals where admitted, both sides of each
  kink.
- Outside the domain the law asserts class only: finite stays finite, or
  becomes the same non-finite kind as the reference.
- Use generated inputs wherever both runtimes are present. Keep the seeds as
  example rows.
- Set a generation budget per op class. The Python component runs 8 cases per
  property today.

Done: each tolerance-bounded op has a declared domain, and a counterexample
shrinks to a small, readable tensor.

### TL-57. Reference vectors in the artifact; local verification without PyTorch

Depends: TL-21, TL-47, TL-52 · Labels: import, numerics, elixir

Agreement is checked at import, where PyTorch is present. The person running
the model has only Elixir, another machine and perhaps another engine.

- At import, store seeded inputs, reference outputs and selected reference
  intermediates in the artifact, hashed in the manifest, with the tolerance
  rows that applied.
- `mix tensorloom.verify PATH` runs the model on the caller's engine and
  reports per-output error against bound.
- One definition of `close`: generate the Elixir comparator from the same
  LawSpec definitions as the Python one (**verify** by building a shared unit
  for both manifests).
- The report names its tier of evidence: generated inputs at import, or
  recorded vectors.
- An engine with no tolerance row reports "unverified on this engine", never
  a pass.

Done: the MLP artifact verifies on a machine with no Python, and corrupting
one weight byte makes verification fail.

### TL-58. Determinism and cross-engine agreement

Depends: TL-17, TL-19, TL-52 · Labels: laws, numerics, nx

- Repeatability law: one engine, one machine, same inputs give bit-identical
  results. Where an engine cannot promise that, record the exception and the
  bound that replaces it.
- Cross-engine law: the default Nx backend against each accelerated one,
  using the TL-52 table.
- Every manifest and report records engine and version, arithmetic-relevant
  processor features, thread count and precision settings.
- Random ops are compared by shape, dtype and distribution unless a mask or
  key is supplied.

Done: the conformance summary has three columns per op class: repeatable,
engine against engine, engine against PyTorch.

---

## M1. An Nx backend for the operations that already exist

Add no new operations here. The existing 114 conformance cases define correct.

### TL-06. Add Nx and the type mapping

Depends: TL-02 · Labels: elixir, nx

- Add `nx`. Keep accelerated backends optional.
- `Tensorloom.Nx.Type` maps graph types to Nx types and back.
- Bool: Nx has no boolean type and uses `{:u, 8}`. Define what `where`,
  masks, comparisons and logical ops return so that Bool survives a round trip.
- Graph axis names never realign operands. Decide whether they become Nx
  named axes or are dropped at the boundary.
- Scalars, tuples and string-keyed dictionaries are plain Elixir terms.

Done: a law states that graph type to Nx and back is the identity over the
admitted profile, with Bool as example rows.

### TL-07. Define the functional runtime contract

Depends: TL-02 · Labels: design, elixir, nx

PyTorch modules mutate buffers; Elixir values are immutable.

```text
run(params, buffers, inputs, opts) -> {result, new_buffers}
opts: training (boolean), key (random key)
```

- `params` and `buffers` are maps keyed by canonical state ID.
- An alias resolves to its canonical ID, so shared weights are one entry and
  gradients accumulate into it.
- Constants are in neither map and cannot be written.
- `new_buffers` holds every buffer, changed or not.
- `requires_grad: false` parameters are excluded from differentiation.
  `persistent: false` buffers are excluded from saved state.

Done: the contract is in `graph_notation.txt`.

### TL-08. Load graph state into Nx tensors

Depends: TL-06, TL-07 · Labels: elixir, nx

- `Tensorloom.Nx.State.load/1` returns `{params, buffers, constants}` from a
  validated graph, with aliases resolved.
- Dtype and shape are preserved exactly, zero-extent tensors included.

Done: a law states that every entry has its declared shape and dtype and that
two aliases resolve to one key. Mutation: a loader that copies aliased data
into a second entry.

### TL-09. Interpreter skeleton, structured values and `call`

Depends: TL-08 · Labels: elixir, nx

- `Tensorloom.Nx.run/4` walks ordered ops with an environment of values.
- Value expressions: references, literals, tuples, dictionaries.
- Ops: `identity`, `tuple`, `dict`, `getitem`, `call`.
- A region sees only its declared inputs.
- An unknown op returns `unsupported-operation` with the op ID.
- Dispatch reads `priv/operations.json`. Add an Nx entry to an op's
  `lowerings` as its kernel lands.
- **Tracing rule for every kernel:** call only `Nx.*` functions on tensors. No
  `Kernel` arithmetic, and no Elixir branching on tensor values. TL-19
  depends on it.

Done: a structural-only graph runs, and an unregistered op returns the
diagnostic.

### TL-10. Elementwise, comparison and logical kernels

Depends: TL-09, TL-17 · Labels: nx, ops

Ops: `abs`, `add`, `sub`, `mul`, `div`, `neg`, `pow`, `exp`, `log`, `sqrt`,
`relu`, `sigmoid`, `tanh`, `maximum`, `minimum`, `eq`, `ge`, `gt`, `le`, `lt`,
`logical_and`, `logical_not`, `isneginf`, `where`, `masked_fill`, `cast`,
`clone`, `contiguous`.

- Broadcasting aligns from the right; extent 0 against 1 gives 0.
- The profile has no implicit dtype promotion. Mixed dtypes need `cast`.
- Integer division and integer `pow` match the reference.
- NaN and signed infinities match by kind.

Done: these ops' rows of the shape and dtype law pass on Nx.

### TL-11. Shape and layout kernels

Depends: TL-09, TL-17 · Labels: nx, ops

Ops: `reshape`, `permute`, `transpose`, `slice`, `select`, `cat`, `stack`,
`pad`, `empty_sequence`.

- `reshape` with `-1` and zero extents, as tested in `test/core_test.exs`.
- `slice` clips bounds as Python does.
- `cat` and `stack` over an empty sequence.

Done: output shapes equal `Tensorloom.Shape` inference on every generated
case, and values pass.

### TL-12. Reduction and matrix-product kernels

Depends: TL-09, TL-17 · Labels: nx, ops

Ops: `sum`, `mean`, `prod`, `var`, `amax`, `amin`, `amax_or_zero`,
`reduce_max`, `all`, `matmul`, `grouped_matmul`, `batch_count`.

- Reductions over empty axes and over all axes keep the documented rank.
- `mean` of an empty tensor is NaN in the reference.
- `var` has biased and unbiased forms; BatchNorm uses both.
- `matmul` promotes and demotes vectors and broadcasts batch dimensions.

Done: the reduction and matmul rows pass, including the six Bool-matmul
regression rows.

### TL-13. Indexing and window kernels

Depends: TL-11, TL-17 · Labels: nx, ops

Ops: `gather`, `index_rows`, `unfold`, `pool_values`, `pool_indices`,
`pool_divisor`, `causal_mask`.

- An out-of-range index is a diagnostic, not a wrapped or clamped lookup. The
  check depends on values, so under JIT it needs `runtime_raise/1` or a
  host-side check (see TL-19).
- Max pooling returns the first maximum on ties, as flattened indices.
- Average-pooling divisors differ with padding inclusion and `ceil_mode`.

Done: the expanded conv, max-pool and average-pool cases pass.

### TL-14. Control flow: `branch` and `loop`

Depends: TL-09, TL-17 · Labels: nx, ops

- `branch` evaluates exactly one region. The predicate is a Bool scalar or a
  rank-zero Bool tensor.
- Fixed-count `loop`: exactly that many applications; zero is the identity.
- Convergence `loop`: test before the first pass and after the last allowed
  one; fail with `loop-budget` if the condition still holds.
- Loop state may be structured.

Done: `ControlExecution` passes. Mutation: an interpreter that evaluates both
regions.

### TL-15. Effects: buffer writes, training mode, randomness

Depends: TL-07, TL-09, TL-17 · Labels: nx, ops

- `copy_buffer` writes into `new_buffers`; later reads in the run see it.
- `training` reads `opts[:training]`.
- `rand_like` and `dropout` take a key and return it advanced. `Nx.Random` is
  key-based.
- `reciprocal_counter` and `require_batch`, used by BatchNorm.
- PyTorch draws from a global stream, so streams will not match. Only
  mask-driven dropout is compared by value.

Done: `BatchState` passes, including successive updates and eval mode.
`DropoutExecution` passes for supplied masks.

### TL-16. Input guards and symbolic-dimension constraints

Depends: TL-09, TL-17 · Labels: nx

Generated PyTorch modules call `guard_inputs`. Nx needs the same checks and
codes.

- Check inputs against the graph's input types before running.
- Bind symbolic extents from actual shapes; check consistency and declared
  bounds.
- Discharge the constraints `infer/2` returns.
- Codes: `input-type`, `input-shape`, `symbolic-guard`.

Done: the `WrongRank` and `WrongDtype` rejection cases pass on Nx.

### TL-17. Run the conformance law against Nx

Depends: TL-09, TL-23, TL-52, TL-53 · Labels: laws, nx, python

The 114-case domain lives in the Python component, which already calls Elixir
through `scripts/graph.exs`.

- Add a `run` action to `scripts/graph.exs`: graph and inputs in, outputs and
  new buffers out.
- Add an Nx lowering constructor beside `Native` and `Expanded` in
  `python/laws/conformance.lawspec`, with its binding in `python/lawspec.edn`
  and class in `law_domain.py`.
- The adapter returns Nx results in the existing `Observation` shape.
- Declare which families do not apply: `SavedExport`, `CapturedExport` and the
  saved-conditional families are PyTorch export artifacts.
- Transport must carry NaN and infinities. The bridge sets `allow_nan=False`
  and Erlang's `:json` has no encoding for them.
- Give Nx its own tolerance rows. Measure before copying PyTorch's.

Done: `npm run verify` reports the Nx lowering as its own column, each family
passed, failed or not applicable. Land this early; TL-10 to TL-16 turn
families green.

### TL-18. Library operations on Nx: expanded, then fused

Depends: TL-10 to TL-15 · Labels: nx, ops

The 13 library ops (`linear`, `softmax`, `attention`, `conv2d`, `max_pool2d`,
`avg_pool2d`, `layer_norm`, `batch_norm`, `embedding`, `dropout`, `rnn_cell`,
`gru_cell`, `lstm_cell`) expand into primitives through `Tensorloom.Library`.

- First run them by calling `expand/1`. No new kernels.
- Then add fused kernels as a second Nx lowering, using `Nx.conv`,
  `Nx.window_max`, `Nx.window_sum`, `Nx.window_mean` and `Nx.take`. Check
  padding, dilation and ceil-mode semantics against the reference.
- Fused kernels are required for M4. Window extraction through `unfold` is
  too slow and large for real models, and core-ATen capture (TL-27) delivers
  convolution, pooling and normalisation as fused ops.
- Fully masked attention rows give zero attention, not NaN.
- Stable softmax on large logits and empty axes.

Done: `ModuleExecution`, `AttentionExecution`, `CellExecution`,
`EmbeddingExecution` and `SoftmaxBoundaries` pass on both Nx lowerings.

### TL-19. Compile by tracing the interpreter

Depends: TL-14, TL-15, TL-18 · Labels: nx, compiler

`Nx.Defn.jit/2` and `Nx.Defn.grad/1` accept anonymous functions that call
`Nx.*`. An interpreter that obeys the tracing rule in TL-09 is therefore
compiled by wrapping it. No Elixir source emitter is needed for static graphs.

- `Tensorloom.Nx.compile(graph, opts)` returns a JIT-compiled `run/4`.
- Guards (TL-16) read shapes, which are static under tracing.
- A tensor-predicate `branch` and a convergence `loop` need `cond` and
  `while`, which exist only inside `defn`. Write small `defn` helpers that
  take the region closures. Read from Nx source and tests, not yet run:
  - `defn` accepts anonymous-function arguments and calls them.
  - A `defn` called while a trace is active runs inline, so the interpreter
    can call the helpers mid-trace.
  - `cond` traces every branch and runs one. Branches may use outer tensors.
  - A `while` body may not touch any tensor from outside the loop, and must
    return the same shape, type and names it was given. The graph's `loop`
    already carries one structured value and nothing else. The helper must
    add the pass counter, and any buffers and random key the body uses, to
    that state.
- Report `loop-budget` and out-of-range indices with
  `Nx.Defn.Kernel.runtime_raise/1`.
- If the helper approach fails, stop and ask. Source emission is the
  fallback, and the maintainer decides it then.

Done: the compiled function passes the same conformance column as the plain
interpreter and agrees with it exactly on every case.

### TL-20. Gradients on Nx

Depends: TL-19 · Labels: nx

- `grad` of a scalar function of the result with respect to `params`.
- Frozen parameters get no gradient. Aliased parameters get one accumulated
  gradient.
- Embedding gradients, including `padding_idx`.
- The TL-17 adapter returns gradient observations.

Done: gradient observations pass for every applicable family; the
`DuplicateParameter` mutation is rejected on Nx; `examples/demo.exs` prints
the same three results from Nx as from PyTorch.

---

## M2. Scale

### TL-21. Store weights outside the graph JSON

Depends: TL-08 · Labels: format, python, elixir

`capture.py` writes `tensor.detach().tolist()` into each state entry, and
`compile_source` pastes it into generated Python.

- A state entry carries inline `data` (small fixtures) or a `store`
  reference: file, tensor key, dtype, shape, byte length, hash.
- Format: safetensors. It holds raw tensors and runs no code on load.
- Python writes at capture. Elixir reads into Nx; the `safetensors` Hex
  package exists (**verify** its dtype coverage).
- Validation checks shape and dtype from the header without loading data.
- Aliases stay in the graph and never duplicate bytes.

Done: a law states that capture then load is bit-identical for every admitted
dtype, including NaN payloads, infinities and zero-extent tensors.

### TL-22. Graph format version 2

Depends: TL-21 · Labels: format, decision

`validate/1` rejects anything but `version: 1`.

- Define version 2: external weights, wider dtypes, a manifest block (source,
  capture method, tool versions, weight hashes).
- Keep reading version 1. A pure `upgrade/1` from 1 to 2.
- Update `graph_notation.txt`.

Done: a law states that upgrading preserves the inferred result type and
every state identity.

### TL-23. Replace the per-call subprocess bridge

Depends: none · Labels: infra, python, elixir

Python's `elixir()` starts `mix run` per call. Elixir's compiler starts Python
per call.

- One long-lived worker per side, speaking line-delimited JSON, with the same
  diagnostics and failure behaviour.
- Keep the one-shot path for the scripts.

Done: a full `npm run verify` starts Elixir once per component, with wall
time recorded before and after.

### TL-24. Widen the tensor profile

Depends: TL-06 · Labels: profile, decision

`type!/2` admits Float32, Float64, Int64 and Bool. Checkpoints use half
precision; captured graphs use Int32 and UInt8.

- Admit Float16, BFloat16, Int8, Int32 and UInt8. Nx has all of them.
- Tolerance rows per new dtype (TL-52).
- Decide: the IR gains promotion rules, or stays explicit and capture inserts
  casts.

Done: the shape and dtype law covers every admitted dtype, and each kernel
family has a case per new dtype.

### TL-25. Device placement

Depends: TL-07 · Labels: profile, decision

Every tensor type has a `device` field and validation admits only `cpu`. In
Nx, placement belongs to the backend the caller picks.

- Decide: device is capture-time metadata the Nx backend ignores, or a type
  with transfer ops.
- Decide: capturing a model on an accelerator moves it to CPU with a recorded
  note, or fails.

Done: a model captured on CPU runs unchanged on an accelerated Nx backend.

### TL-26. Shape-keyed compilation and benchmarks

Depends: TL-19 · Labels: nx, performance

Graph extents may be symbolic. Nx compiles per concrete shape.

- Cache compiled functions by input shape (**verify** what the chosen
  compiler already caches).
- Offer padding to bucketed sizes.
- Benchmark interpreter, JIT on the default backend, JIT on an accelerated
  backend, and PyTorch, for the MLP and convolution fixtures.

Done: a second call at a seen shape does not recompile; the table is in the
docs.

### TL-61. Make the Elixir library usable as a dependency

Depends: TL-19 · Labels: elixir, infra

A consumer application needs graph validation, the Nx runtime and the
artifact loader. Today the project is shaped for its own test suite.

- `mix.exs` adds `generated/elixir` to the compile paths in every
  environment. Restrict it to test.
- `Tensorloom.LawAdapters` and `Tensorloom.MatrixShape` ship in `lib/`. Move
  them to test support.
- `Tensorloom.Compiler` finds Python at `.venv/bin/python` under the library
  root. Take the interpreter from configuration.
- Nx is required; accelerated backends, Python and Node are not.

Done: a fresh Mix project depending on Tensorloom compiles and runs the MLP
fixture on Nx with no Python or Node installed.

---

## M3. Capture breadth

Stop mapping `torch.nn` modules one at a time. Capture PyTorch's core ATen
operators and let layers fall out.

### TL-27. Capture through `torch.export` and core-ATen decomposition

Depends: none · Labels: capture, python, decision

`capture.py` matches about a dozen module classes and maps 37 ATen names.
`ExportedProgram.run_decompositions()` lowers an exported model to the core
ATen set; about 190 operator overloads carry the `core` tag on PyTorch `main`
(**verify** for the pinned version).

- A third capture method, explicit like the others, with no fallback.
- Map each core op through the registry's `imports`. Fused core ops such as
  convolution, pooling, layer and batch normalisation and embedding map to
  the existing library ops.
- Keep stack traces and module paths as metadata.
- Decide: strict or non-strict export. Capture uses `strict=True` today, and
  research code often needs non-strict.
- Export fixes training or eval mode at capture. Capture both and join them
  under a `training` branch.
- Inputs by keyword, and dataclass or named-tuple outputs, become tuples and
  dictionaries with their names recorded.
- Core-ATen loses layer structure. Recover it two ways, and do not
  pattern-match primitives back into layers:
  - Leave undecomposed the operators the registry already has as library ops,
    through the decomposition table.
  - Group nodes by originating module into nested `call` regions
    (**verify** that export records the module path per node).
- The FX method stays for readable layer-level graphs.

Done: every model in the current conformance suite captures through the new
method and passes on both PyTorch lowerings.

### TL-28. Coverage report

Depends: TL-27 · Labels: capture, tooling

Capture stops at the first unsupported op. Planning needs the whole list.

- `python -m tensorloom.cli coverage MODEL` prints each core op used, its
  count, and registry support per lowering. Machine-readable.
- Run it on the M4 targets and commit the result.

Done: the report exists for each M4 target. It replaces the provisional op
lists in TL-30 to TL-35.

### TL-29. A per-operation law template

Depends: TL-04, TL-17, TL-54, TL-55 · Labels: laws, tooling

The current law enumerates hand-built cases per layer family. That does not
scale to a few hundred ops.

- One generic law: for every registered op and generated valid argument set,
  each lowering passes in shape, dtype, values and gradients.
- Comparator from the op's numeric class; inputs from its declared domain.
- Argument generators derived from the registry signature, bounded in rank
  and extent.
- Each op names one invalid argument set and its diagnostic.
- A scaffold command creates the registry entry and the stubs.

Done: three existing ops use the template, and adding an op touches the
registry, one kernel per backend and no test code.

### Operation batches TL-30 to TL-35

Each depends on TL-28 and TL-29. Each op is done when it passes the template law on
PyTorch and Nx. The lists are provisional until TL-28 reports.

| Item | Batch | Examples and decisions |
| --- | --- | --- |
| TL-30 | Elementwise | `gelu`, `elu`, `leaky_relu`, `hardtanh`, `erf`, trigonometric and hyperbolic ops, `rsqrt`, `reciprocal`, `clamp`, rounding ops, `sign`, `log1p`, `expm1`, `remainder`, `fmod`, bitwise ops, `ne`, `isnan`, `isinf`, `log_softmax` |
| TL-31 | Creation and shape arithmetic | `full`, `arange`, `linspace`, `expand`, `repeat`, `squeeze`, `unsqueeze`, `flip`, `split`; integer shape values as graph values. Capture rejects any non-identifier shape expression today (`unsupported-symbolic-expression`). Done also needs a position table built from the input length to capture. |
| TL-32 | Indexing | `index`, `index_put`, `scatter`, `scatter_add`, `topk`, `sort`, `argmax`, `argmin`, `cumsum`. Reject data-dependent shapes (`nonzero`, `masked_select`) with a named diagnostic. |
| TL-33 | Convolution and resampling | 1-D and 3-D convolution, transposed convolution, reflection and replication padding, adaptive pooling, upsampling in each mode with both corner conventions. Decide whether to admit symbolic spatial extents, which shape inference rejects today. |
| TL-34 | Normalisation | `native_group_norm`, instance norm, 1-D and 3-D batch norm, weight and spectral norm as captured parametrisations. Compare buffer updates in both modes. |
| TL-35 | Attention | Key-padding masks combined with attention masks; grouped-query attention in the expanded lowering, rejected today; `einsum`; rotary and relative positions as the targets need. Done also needs a two-layer encoder of PyTorch's own layers to pass on outputs and gradients. |

### TL-36. Functionalise in-place operations; capture buffer mutation

Depends: TL-27 · Labels: capture

Capture rejects in-place activations and dropout, and the export path raises
`unsupported-mutation` on any buffer or input mutation.

- In-place ops on intermediates become their pure forms.
- Buffer mutations become `copy_buffer` ops in effect order.
- Input mutation stays rejected.

Done: a model with in-place ReLU and training-mode BatchNorm captures through
export and matches state updates.

### TL-37. Multi-layer and bidirectional sequence modules

Depends: TL-27 · Labels: capture

Sequence capture supports one layer and one direction. Decomposition may
already unroll stacked and bidirectional modules (**verify**); add only what
it does not. Reject packed sequences.

Done: a two-layer bidirectional LSTM passes on outputs, final states and
gradients.

### TL-38. Lifted constants, tied weights, unusual state

Depends: TL-21, TL-27 · Labels: capture

- Constants lifted by export, stored through TL-21.
- Tied weights that are views or transposes of another parameter.
- Parametrisations, parameter lists and dictionaries.

Done: a language-model head tied to its embedding captures as one parameter
with one gradient.

---

## M4. Real published models

Each target is a published checkpoint, imported with weights, run on Nx and
compared with PyTorch on fixed inputs. Run TL-28 on each first.

### TL-39. Whole-model law and comparison tool

Depends: TL-17, TL-18, TL-21, TL-52 · Labels: laws, numerics, tooling

Per-op agreement does not imply whole-model agreement, and a wrong op is hard
to find from final logits. A tolerance tuned until the model passes is not
evidence.

- A tool compares every intermediate value by graph ID in two modes:
  - **free-running:** each backend uses its own upstream values. Measures
    accumulated error.
  - **reference-fed:** each Nx op receives PyTorch's inputs to that op.
    Measures local error; every op must meet its single-op bound.
- A law over a registered list of models and a few seeded inputs requires
  both: reference-fed within per-op bounds, free-running within a declared
  model bound.
- The model bound is recorded with its derivation: observed growth per layer
  times a stated safety factor.
- Task-level agreement as well: same top-k classes, same greedy tokens.
  Assert it only where the reference margin exceeds the model bound, and
  report how many inputs that excluded.

- Mutation: perturb one intermediate op in a multi-layer graph by a fixed
  multiple of its tolerance. The law must reject it.

Done: the MLP fixture is the first registered model, and the mutation is
located at the perturbed op.

### TL-40 to TL-42. Target models

Each depends on TL-19, TL-28 and TL-39, and is done when it passes the
whole-model law from raw inputs.

| Item | Target | Also depends on | Notes |
| --- | --- | --- | --- |
| TL-40 | An 18-layer residual CNN with ImageNet weights | TL-33, TL-34, TL-36, TL-43 | Eval mode, fixed images, same top-5. |
| TL-41 | A tiny or small patch-based vision transformer | TL-35, TL-43 | Patch embedding, GELU, learned positions. |
| TL-42 | The smallest encoder-only and decoder-only text transformers | TL-35, TL-38, TL-43 | Tied embeddings, causal and padding masks. Greedy decoding re-runs the full forward pass per token; a cached decode is out of scope. |

### TL-64. Target: Qwen3-0.6B

Depends: TL-42, TL-18, TL-21, TL-24 · Labels: model

A current small language model, and a real request: an Elixir/Nx project
(`trinity_coordinator`) already runs an adapted copy by hand.

From the model card: `Qwen/Qwen3-0.6B`, a causal language model; 0.6B
parameters, 0.44B outside the embedding; 28 layers; grouped-query attention
with 16 query heads and 8 key-value heads; context 32,768; loads with
`AutoModelForCausalLM` and needs `transformers` 4.51 or later; arXiv
2505.09388.

- Run TL-28 first. Expect grouped-query attention and rotary positions
  (TL-35), an RMS-style normalisation and a SiLU-gated feed-forward layer
  (**verify** all four from the coverage report).
- `torch_dtype="auto"` loads the checkpoint's stored precision, likely half
  precision. Compare at that precision and at Float32.
- Compare logits on fixed token inputs, then tokens over a short greedy
  decode. The card warns against greedy decoding for output quality in
  thinking mode; that does not matter for an agreement check. Sampled
  decoding is not comparable across frameworks.
- Check both prompt modes of the chat template (TL-43).
- Without a key-value cache each token re-runs the full pass, so keep decode
  lengths short. A cached decode is a separate item if wanted.
- Optional second reference: the existing hand-written Nx implementation.

Done: passes the whole-model law from raw text in both prompt modes, and
imports through TL-48 once M5 exists.

### TL-43. Pre-processing and post-processing

Depends: none · Labels: model, elixir

- Tokenizers: load the published definition with the Elixir `tokenizers`
  binding.
- Chat templates: models such as Qwen3 ship a Jinja2 template that builds the
  prompt, including mode switches. Render it in Elixir or record rendered
  prompts; do not hand-write the format.
- Images: resize, crop and normalise, with the interpolation mode pinned to
  the reference.
- Record the configuration in the artifact manifest.

Done: a law states that token IDs and pixel tensors match the reference on a
fixed corpus.

### TL-44. Fine-tuning smoke test

Depends: TL-20, TL-40 · Labels: model, nx

Run N plain SGD steps, written by hand in both frameworks, from the same
weights and data order. Include a BatchNorm model so buffer threading runs in
training mode.

Done: parameters after N steps agree within a declared tolerance, with N and
the reason recorded.

---

## MA. Axon target

Plain Nx gives a function. Axon gives a model users can train, inspect and
compose with the rest of the Elixir ecosystem. Both items rest on my memory
of Axon's API (**verify** against its source before starting).

### TL-62. Emit an Axon model

Depends: TL-07, TL-18, TL-19 · Labels: axon, compiler, decision

- `Tensorloom.Axon.build(graph)` returns an Axon model and its initial state.
- A library op whose semantics match an Axon layer becomes that layer. Every
  other op or region becomes a custom layer wrapping the Nx kernel, so
  coverage equals the Nx backend's from the first day.
- Map the TL-07 contract onto Axon's: parameters and buffers to its model
  state, frozen parameters to non-trainable, `training` to its train and
  inference modes, the random key to its own.
- Shared weights must stay one parameter. Decide how to express an alias in
  Axon, and reject graphs it cannot express.
- Add an Axon column to the conformance law. Axon layers are not trusted to
  match: each mapped layer passes the same cases as the Nx kernel it replaces,
  or falls back to the custom layer.
- Record a decision for the Axon target.

Done: every conformance family that passes on Nx passes on Axon, and the
`DuplicateParameter` mutation is rejected there.

### TL-63. Train and ship through Axon

Depends: TL-44, TL-47, TL-48, TL-62 · Labels: axon, model, import

- Repeat the fine-tuning smoke test (TL-44) with Axon's training loop and a
  stock optimiser, against the hand-written SGD result.
- The artifact loads as an Axon model as well as an Nx function.
  `mix tensorloom.import` takes `--target axon`.
- `mix tensorloom.verify` checks the Axon form against the recorded vectors.

Done: an imported M4 model fine-tunes through Axon's loop, and its parameters
after N steps agree with the Nx result within the declared tolerance.

---

## M5. The arXiv front door

### TL-45. Resolve an arXiv ID to a loadable model

Depends: none · Labels: import, design

arXiv hosts no models. Research repositories have no standard entry point.

- Primary source: hub checkpoints tagged `arxiv:<id>` (**verify** the query
  and its terms of use).
- Secondary source: a mapping file in this repository, with the code revision
  pinned by commit hash.
- A resolved record has: code revision, checkpoint, a loader (a hub library's
  standard loader, or a Python snippet from the mapping file), and example
  inputs with their dynamic dimensions.
- Several checkpoints for one paper: list them and require a choice.
- Nothing found: say so and exit. Never guess from the paper text.

Done: the three M4 targets resolve from their arXiv IDs to pinned records,
and arXiv 2505.09388 lists the Qwen3 checkpoints and requires a choice.

### TL-46. Run untrusted model code in a sandbox

Depends: TL-45 · Labels: import, security

Capture executes the authors' Python. Pickle checkpoints execute code on load.

- Docker is the runtime, and an import-time requirement.
- No network after the download step, a read-only source tree, no host
  credentials, resource limits.
- The environment is built from the repository's declared dependencies, on
  the pinned PyTorch version only. Code that needs another version is a named
  failure.
- The README states that policy and when to widen it: when a wanted model
  cannot run on the pinned version, add that version with its own conformance
  run, since export output differs between versions.
- Safetensors by default. Pickle needs an explicit flag and loads in
  weights-only mode. Remote-code flags on hub loaders stay off.
- Only the artifact (TL-47) leaves the sandbox.

Done: a test repository that tries to read a host file and open a socket
during import does neither, and the import reports the attempt.

### TL-47. The packaged model artifact

Depends: TL-19, TL-22 · Labels: format, import

One directory or archive holding:

- `graph.json` at format version 2, and weight files with hashes.
- Pre-processing configuration and reference vectors (TL-57).
- A manifest: arXiv ID, source revision, checkpoint, both licences, tool and
  registry versions, capture method, coverage report, and the whole-model
  result with its tolerance.

The loader rejects a hash mismatch and an artifact that needs ops the
installed registry lacks.

Done: Elixir loads and runs the artifact with no Python installed; a law
covers both rejections.

### TL-48. The import command

Depends: TL-40, TL-41, TL-42, TL-45, TL-46, TL-47, TL-61 · Labels: import, elixir

```bash
mix tensorloom.import arxiv:NNNN.NNNNN --checkpoint NAME --out models/name
```

- Steps: resolve, download, sandboxed capture, weight extraction, conformance
  run, artifact write. Each reports separately.
- A failed conformance run writes no artifact unless forced; a forced
  artifact is marked unverified.
- Python is needed at import time only.

Done: each M4 target imports with one command.

### TL-49. Actionable failure reports

Depends: TL-28, TL-48 · Labels: import, tooling

- Unsupported ops: the full coverage report with user-code locations.
- Export failures: the construct and source line, classed as data-dependent
  control flow, custom autograd, native extension, unsupported dependency or
  other.
- Conformance failures: the first diverging op from TL-39.
- Optional output ready to paste into an issue.

Done: each failure class has a fixture model and a snapshot of its report.

### TL-50. Licence and provenance

Depends: TL-47, TL-48 · Labels: import

- Record the code licence and the weight licence separately.
- Write no artifact when no licence is found, unless overridden.
- Carry attribution text into the artifact.

Done: each M4 manifest shows both licences and their sources.

### TL-51. Import walkthrough and support matrix

Depends: TL-48 · Labels: docs

- A tutorial from arXiv ID to a prediction in an Elixir session.
- A support matrix generated from the registry: op by lowering, with
  conformance status.
- The verified models and their tolerances.
- What will not import, and why.

Done: a reader with only Elixir can run an imported artifact, and a reader
with both runtimes can import a new one.

---

## Deferred

### TL-60. Typespecs and a dialyzer gate

Depends: TL-01, TL-19, TL-20 · Labels: elixir, infra, process

Decided 2026-11-30: not yet. `lib/` has no `@spec` today, and the Nx backend
is about to change the public types.

**Cut this when** TL-19 and TL-20 have merged. **Cut it earlier if** code
outside the repository starts calling the Elixir API, or a defect reaches
review that a type check would have caught. **Finish it before** M5. An
unrelated change touching a function is not a trigger.

- Name the shared types once, each with a `@typedoc`: graph, region, value
  expression, value type, state entry, operation, diagnostic, the result
  tuple, and the Nx runtime's params, buffers and options.
- The JSON-map value model stays (`ref:DEC-graph`). No structs.
- `@spec` on every public function in `lib/`. `term()` only where the shape
  cannot be known.
- Dialyzer with a cached PLT, excluding build output; reporting first, then
  blocking at zero warnings. No ignore entry without a recorded reason.
- Replace the "Not in force until TL-60" line in `CLAUDE.md` with the rules
  and add the dialyzer command to its gates.

Done: dialyzer is clean and blocking in CI, and every public function in
`lib/` has a spec.
