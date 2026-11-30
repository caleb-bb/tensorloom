---
id: tensorloom.nx-import-issues
kind: explanation
title: Issue backlog for importing published models into Elixir and Nx
---
# Issue backlog: from the current repo to `arXiv ID -> running Nx model`

This is a draft backlog, written as issues ready to be cut on the repository.
Nothing here has been filed. The repository had no open or closed issues when
this was written (2026-11-29).

## How to read this

**The goal.** Given an arXiv identifier, produce an Elixir module that runs the
paper's model on Nx, with the published weights, and with evidence that it
computes what the PyTorch original computes.

**What "import from arXiv" can mean.** arXiv hosts papers, not models. The
importable thing is the PyTorch code and checkpoint the authors published
elsewhere. The backlog therefore ends with a resolver from paper to code and
weights, and treats that code as untrusted.

**Scope of the goal.** The forward pass of models that `torch.export` can
capture, for inference and fine-tuning. Out of scope: reproducing a training
run, and code that will not export (custom autograd functions, hooks, native
extensions).

**Where the repo stands today.** Each line below is the gap one milestone closes.

| Problem | Today | Milestone |
| --- | --- | --- |
| Execute in Elixir | No numeric code; `mix.exs` has no Nx dependency | M1 |
| Weights | Inlined in graph JSON as nested lists | M2 |
| Profile | Dense CPU, Float32/64, Int64, Bool | M2 |
| Capture | About a dozen module types, 81 registry ops, 37 ATen mappings | M3 |
| Whole models | One committed MLP fixture | M4 |
| Numerical agreement | Tolerance comparison exists for PyTorch against PyTorch, on seeded fixtures | MN |
| Paper to model | Nothing | M5 |

**Conventions.**

- IDs are local to this document (`TL-01` and so on). They are not GitHub numbers.
- "Depends on" lists hard prerequisites only.
- Every issue that adds behaviour adds a law before or with the code. See TL-04.
- Items marked **verify** rest on my recollection of an external tool and were
  not checked against its documentation.

## Dependency outline

```text
M0 groundwork      TL-01 .. TL-05, TL-59
        |
MN numerical       TL-52 .. TL-58   (cross-cutting; TL-52 and TL-53 before TL-17)
        |
M1 Nx backend      TL-06 .. TL-20   (TL-17 is the oracle; most of M1 lands behind it)
        |
M2 scale           TL-21 .. TL-26
        |
M3 capture breadth TL-27 .. TL-38   (TL-27 and TL-28 first; the rest are parallel)
        |
M4 real models     TL-39 .. TL-44
        |
M5 arXiv front door TL-45 .. TL-51

Deferred tooling   TL-60            (after TL-19 and TL-20; must finish before M5)
```

MN was added after the first draft, so its IDs follow TL-51 and sit out of
numeric order. M1 and M3 are independent until M4. M3 can start as soon as TL-27 is agreed,
using the existing PyTorch backend to check new ops.

---

## M0. Groundwork

### TL-01. Add CI that runs setup, verify, demo and `mix test`

- **Labels:** infra
- **Depends on:** none

**Problem.** The repository has no `.github` directory. The validation doc
records one manual fresh-checkout run dated 2026-10-26. Every later issue relies
on the conformance suite as its oracle, so the suite has to run on every change.

**Scope.**
- A workflow that runs `npm ci`, `mix local.hex --force`, `npm run setup`,
  `npm run verify`, `npm run demo`, `mix test`.
- Cache `.venv`, `deps`, `_build` and the Canon grammar cache.
- Treat verify's exit code 2 (tests pass, Canon review pending) as a distinct,
  non-failing status. Exit code 1 fails the build.
- Upload `artifacts/verification-summary.json`.
- Run `mix compile` before verify, or make `scripts/verify.mjs` do it. Python
  calls Elixir with `mix run --no-compile` under the dev environment, and
  verify never builds that environment, so the Python component can run
  against stale Elixir after a change under `lib/` or to the registry.
- Report a Canon crash separately from a Canon finding. `scripts/verify.mjs`
  exits 1 for both a failed test and a crashed Canon process. The pinned Canon
  CLI segfaulted on `canon check` and `canon vet` on untouched `main` under
  Node 22.23.5 in a Linux container; find out whether CI runners reproduce it.
- Find out whether LawSpec emits formatted Elixir tests. `CLAUDE.md` formats
  authored files only, by explicit path, because `.formatter.exs` also matches
  the generated tests. If they are formatted, or once they are excluded from
  `.formatter.exs`, switch the gate to `mix format --check-formatted`.
- Decide whether `lawspec fmt --check` becomes a gate. One committed `.lawspec`
  file fails it today.
- Rewrite the provisional "Gates" section of `CLAUDE.md` from the workflow.

**Done when.** A pull request shows the Elixir and Python case counts and fails
on a deliberately broken kernel.

### TL-02. Record the decision to add an Nx execution backend

- **Labels:** decision, docs
- **Depends on:** none

**Problem.** `DEC-compiler` describes one backend: generated PyTorch. Docs and
code cite decisions by reference, so the second backend needs its own record
before code cites it.

**Scope.** A new entry in `canonical_decisions.yaml` covering:
- Target: Nx, with the execution engine (binary backend, EXLA, others) left to
  the caller.
- Goal: forward pass for inference and fine-tuning. Non-goals as listed above.
- The functional state contract from TL-07.
- PyTorch remains the numerical reference and a named trust boundary.

**Done when.** The decision exists, `graph_notation.txt` references it in the
compilation section, and Canon parses the change.

### TL-03. Confirm the canonical repository and fix the README clone URL

- **Labels:** docs
- **Depends on:** none

**Problem.** The README tells users to clone `brain-fuel/tensorloom`. This
checkout's remote is a different owner. One of the two is the upstream and the
docs should say which.

**Done when.** The README, the decision references and `package.json` agree on
one upstream, and a fork note exists if this repository is a fork.

### TL-04. Adopt a law-first rule for new operations and state it in the docs

- **Labels:** process, docs
- **Depends on:** none

**Problem.** The Python conformance suite was migrated from handwritten pytest
cases, so the repository has no worked example of writing the law first. The
remaining work adds a few hundred operations. Each needs a contract that was
not derived from its own implementation.

**Scope.** A short contributor document that fixes the order of work:
1. Write or extend the law and its bounded domain.
2. Generate tests and adapter stubs.
3. Write the adapter. It exposes the code and returns observations.
4. Write the implementation.
5. Add a mutation that the law must reject.

Rules for adapters: no assertions, no boolean verdicts, no fixed fixtures that
shrink the law's stated domain.

**Done when.** The document exists, the provisional "Order of work" section of
`CLAUDE.md` points to it, and TL-05 is the first change that follows it.

### TL-05. Move the verdict out of the Elixir graph-law adapters

- **Labels:** laws, elixir
- **Depends on:** TL-04

**Problem.** In `lib/tensorloom/law_adapters.ex`, `codec/1`, `rewrites/1` and
`resolve_independent/2` compute the result of the check and return a boolean.
The laws in `laws/graphs.lawspec` then say only "must be true". They also run
over one fixed two-operation graph varied by a width from 0 to 8, while the law
titles claim JSON identity and rewrite stability in general.

**Scope.**
- Give LawSpec a graph value type (or a bounded description that the adapter
  expands into a graph) and a generator over ops, arity, tuples and regions.
- Adapters return the decoded graph, the inferred result type and the expanded
  graph. The law compares them.
- Keep the present examples as explicit table rows.
- Add one mutation per law: a codec that drops metadata, an expand that renames
  a shared state reference.

**Done when.** No adapter in that file returns a verdict, and each mutation is
rejected.

### TL-59. Finish the `CLAUDE.md` operational contract for agents

- **Labels:** process, docs
- **Depends on:** TL-01, TL-04

**Problem.** A draft `CLAUDE.md` exists at the repository root. It was written
before CI and the law-first contributor rule existed, so two of its sections
are marked provisional, and no human has reviewed it. Most of this backlog will
be carried out by coding agents, and the rules that keep the laws meaningful
(law first, thin adapters, never loosen a tolerance) are the ones an agent
trying to turn a suite green will break.

**Scope.**
- Human review of the draft.
- Retire each provisional section when its end condition is met. The section
  names its own condition: "Gates" ends with TL-01, "Order of work" ends with
  TL-04. The change that lands each of those issues rewrites the section and
  removes the notice.
- Move task-specific detail into path-scoped files under `.claude/rules/`:
  laws and adapters, capture, the registry, documentation and Canon.
- A session-start hook that installs the toolchain pinned in `.tool-versions`
  and `.python-version`, so an agent session and CI agree. The cloud
  environment used to draft the file refused connections to `repo.hex.pm` and
  `builds.hex.pm`, so no Erlang/OTP build or Hex package could be fetched and
  no gate beyond `lawspec check` could run. The hook needs those hosts allowed.
- A hook or rule file that loads the LawSpec prelude, replacing the "never
  write a `prelude.` name from memory" rule with something checkable.
- Decide whether Canon should parse `CLAUDE.md` or ignore it as it ignores
  `README.md`. This was not tested: the Canon CLI crashed in the drafting
  session.
- Replace backlog IDs in the file with GitHub issue links as issues are cut.
- Add the tolerance table to the trigger list once TL-52 lands.

**Done when.** No provisional notice remains, every command in "Gates" has
been executed by its author, and the file is still short enough to stay
always-loaded.

---

## MN. Numerical agreement (cross-cutting)

**The principle.** Two frameworks will not produce byte-identical floating-point
results in general. Summation order in reductions, matrix products and
convolutions differs. One side may fuse a multiply and an add. Each side has its
own implementation of `exp`, `tanh` and similar functions. So "the same output"
has to be a stated relation, and that relation is what gets tested:

```text
for all x in a bounded domain:  close(target(x), reference(x))
```

Three things then need their own checks:

- **The comparator.** `close` is a definition with laws of its own.
- **The bound.** A tolerance loose enough to pass anything proves nothing, so a
  known-bad result just outside the bound must fail.
- **The domain.** "For all x" only means something over a stated input range.

**What exists.** `python/laws/conformance.lawspec` already has this shape.
`closeSample` checks `|a - b| <= atol + rtol * |b|`. Float32 uses 2e-5 and 2e-6,
Float64 uses 1e-9 and 1e-10, integers and booleans compare exactly, NaN equals
NaN, and infinities must match in sign. Length, shape and dtype are compared, so
a truncated result cannot pass. Values cross as exact rationals.

**What is missing.**

- The tolerances are literals inside `closeTensor`, with one row per dtype and
  no notion of which engine produced the result.
- Numeric inputs are seeded fixtures. Only the shape law uses generated inputs.
- The comparator law checks five point cases. It has no property stating that a
  value just outside the bound is rejected.
- No mutation tests tolerance tightness. The four existing mutations are
  structural (reversed mask, duplicated parameter and so on).
- Nothing lets a user with only Elixir check an imported model on their machine.

### TL-52. Make the tolerance policy a named, checked definition

- **Labels:** laws, numerics
- **Depends on:** none

**Problem.** The tolerances live as numbers inside one function. Adding Nx
engines and more dtypes turns one row per dtype into a table, and the table
needs to be reviewable in one place.

**Scope.**
- A LawSpec table keyed by dtype, target engine and level (single op or whole
  model), giving `rtol` and `atol`. `closeTensor` reads it.
- Engines are named explicitly: PyTorch native, PyTorch expanded, Nx default
  backend, each accelerated Nx backend. An engine with no row cannot pass.
- Properties on the comparator, over generated finite values:
  - `close(b, b)` holds for every `b`.
  - `close(b + d, b)` holds when `|d| <= atol + rtol * |b|` and fails when it
    is larger.
  - A finite value is never close to NaN or to an infinity.
  - The relation is measured against the reference argument; state that it is
    not symmetric, and fix which side is the reference everywhere.
- Signed zero: decide whether `-0.0` and `+0.0` are close, and record it.
- Transport between runtimes must be exact. Keep rationals or raw bytes; never
  a decimal string that can round.

**Done when.** No tolerance literal remains outside the table, the comparator
properties run in both components, and changing a row is a one-line diff.

### TL-53. Negative controls for tolerance tightness

- **Labels:** laws, numerics
- **Depends on:** TL-52

**Problem.** A passing tolerance test says the error is under the bound. It
does not say the bound is meaningful. The suite needs a case that fails when
the bound is too loose.

**Scope.**
- A perturbation mutation: wrap a kernel so it adds an error of a fixed
  multiple of the tolerance to one output element. The law must reject it.
  Run this per dtype and per engine row.
- A second mutation at the model level: perturb one intermediate op in a
  multi-layer graph by that multiple and require the whole-model law to reject.
- A headroom report: for each op, dtype and engine, record the largest observed
  error as a fraction of its bound. Store it as an artifact on every run.
- A ratchet: a row whose bound exceeds the largest observed error by more than
  a stated factor fails review until it is tightened or justified in the table.

**Done when.** Loosening any tolerance row by the stated factor makes a
mutation case pass and therefore fails the suite.

### TL-54. Classify each operation as exact, rounding-bounded or tolerance-bounded

- **Labels:** laws, numerics, ops
- **Depends on:** TL-52

**Problem.** One tolerance for every op hides real bugs in ops that should
agree exactly. Many should: an indexing bug that moves a value one position can
sit inside a relative tolerance when neighbouring values are similar.

**Scope.** Add a `numeric` field to each entry in `priv/operations.json`:

- **exact:** results must be bit-identical. Integer and boolean ops, reshape,
  permute, slice, select, gather, concatenation, `where`, comparisons, `relu`,
  `maximum`, `minimum`, `abs`, `neg`, casts between admitted types.
- **rounding-bounded:** single correctly rounded operations, compared in units
  in the last place with a small stated bound. Add, subtract, multiply, divide,
  `sqrt`. These should be exact under the floating-point standard; the bound
  exists to surface an engine that fuses or reorders, and any non-zero
  observation gets recorded.
- **tolerance-bounded:** everything whose result depends on evaluation order or
  on a library approximation. Reductions, `matmul`, convolution, `exp`, `log`,
  `tanh`, `sigmoid`, `pow`, softmax, the normalisations.

The per-op law from TL-29 picks its comparator from this field. Which class
each op actually achieves on each Nx engine is an empirical question; start
strict and relax a class only with a recorded observation.

**Done when.** Every registry entry has the field, the law uses it, and an
off-by-one mutation in `gather` is rejected even on near-constant inputs.

### TL-55. Bounded numeric input domains and generated inputs

- **Labels:** laws, numerics
- **Depends on:** TL-52

**Problem.** A relative tolerance is meaningless where an op is ill-conditioned.
Subtracting nearly equal values, dividing by a value near zero, or `exp` near
overflow can turn a last-place input difference into an arbitrarily large
output difference in a correct implementation.

**Scope.**
- Each tolerance-bounded op declares its tested input domain as a LawSpec
  refinement: value range per dtype, and exclusions around singular points.
- Generators draw from that domain and always include boundary examples:
  both zeros, the smallest and largest magnitudes in range, subnormals where
  admitted, values on either side of each kink or threshold.
- Outside the domain, the law asserts class only: finite stays finite or
  becomes the same non-finite kind as the reference.
- Replace seeded-only numeric fixtures with generated inputs where both
  runtimes are present. Keep the seeds as explicit example rows.
- Generation budget: the Python component currently runs 8 generated cases per
  property. Set a budget per op class and record it.

**Done when.** Each tolerance-bounded op has a declared domain, and a generated
counterexample shrinks to a small tensor with a readable value.

### TL-56. Separate local error from accumulated error in whole-model checks

- **Labels:** laws, numerics, tooling
- **Depends on:** TL-39, TL-52

**Problem.** Error grows with depth. A whole-model tolerance tuned until the
model passes is not evidence. The model bound should follow from per-op bounds
and the depth, and a failure should say whether one op is wrong or many are
slightly off.

**Scope.**
- Two comparison modes for every intermediate value in a graph:
  - **Free-running:** each backend uses its own upstream values. This measures
    accumulated error.
  - **Reference-fed:** each target op receives the reference backend's inputs
    for that op. This measures local error, and every op must then meet its
    single-op bound from TL-54.
- The whole-model law requires both: reference-fed within per-op bounds, and
  free-running within a declared model bound.
- The model bound is recorded with its derivation: observed growth per layer on
  the reference inputs, times a stated safety factor.
- Task-level agreement in addition to the numeric bound, since it is what users
  care about: same top-k classes, same greedy tokens. Assert it only where the
  reference margin between first and second choice exceeds the model bound, and
  report how many inputs were excluded for that reason.

**Done when.** A report for the MLP fixture shows both modes per op, and the
model-level perturbation mutation from TL-53 is caught in reference-fed mode at
the perturbed op.

### TL-57. Reference vectors in the artifact, and local verification without PyTorch

- **Labels:** import, numerics, elixir
- **Depends on:** TL-21, TL-47, TL-52

**Problem.** Agreement is checked at import time, where PyTorch is present. The
person running the model later has only Elixir, a different machine and
possibly a different Nx engine. They need to check that their outputs are what
they are supposed to be.

**Scope.**
- At import, record seeded inputs, reference outputs and a selected set of
  reference intermediates into the artifact as tensors, with hashes in the
  manifest. Include the tolerance rows that applied.
- A local command:

```bash
mix tensorloom.verify models/name
```

  It runs the model on the caller's engine, compares against the recorded
  vectors with the same comparator, and reports per-output error against bound.
- The comparator on the Elixir side is generated from the same LawSpec
  definitions as the Python side, so there is one definition of `close`
  (**verify** that one law unit can target both components).
- Two tiers of evidence, named as such in the report: generated inputs at
  import time, recorded vectors anywhere.
- An engine with no tolerance row yields "unverified on this engine", never a
  pass.
- Optional check on first load, off by default for large models.

**Done when.** The MLP artifact verifies on a machine with no Python, and
corrupting one weight byte makes verification fail.

### TL-58. Determinism and cross-engine agreement

- **Labels:** laws, numerics, nx
- **Depends on:** TL-52

**Problem.** There are three different questions and they need three answers:
does one engine agree with itself, do two Nx engines agree with each other, and
does each agree with PyTorch.

**Scope.**
- A repeatability law: the same engine on the same machine with the same
  inputs returns bit-identical results on repeated runs. Where an engine cannot
  promise this (threaded reductions, some accelerator kernels), record the
  exception and the bound that replaces it.
- A cross-engine law: Nx default backend against each accelerated backend,
  using the table from TL-52. This isolates engine differences from
  PyTorch-versus-Nx differences.
- The manifest and every verification report record engine name and version,
  processor feature flags relevant to arithmetic, thread count and precision
  settings.
- Random ops are excluded from value comparison unless a mask or key is
  supplied; they are compared by shape, dtype and distributional checks.

**Done when.** The conformance summary has three separate columns (repeatable,
engine against engine, engine against PyTorch) for each op class.

---

## M1. An Nx backend for the operations that already exist

The rule for M1: add no new operations. The existing 114 conformance cases
define "correct", and the Nx backend has to pass the ones that apply.

### TL-06. Add Nx and define the type mapping

- **Labels:** elixir, nx
- **Depends on:** TL-02

**Problem.** There is no tensor library on the Elixir side.

**Scope.**
- Add `nx` as a dependency. Keep an accelerated engine optional.
- A `Tensorloom.Nx.Type` module mapping graph types to Nx types and back.
- Bool: the graph has a Bool dtype and Nx represents booleans as unsigned
  8-bit. Define the mapping, and define what `where`, masks, comparisons and
  logical ops produce so Bool survives a round trip (**verify** Nx type names).
- Axis names: graph axis names are optional and never realign operands. Decide
  whether they map to Nx named axes or are dropped at the boundary.
- Scalars, tuples and string-keyed dictionaries as plain Elixir terms.

**Done when.** A law states that mapping a graph type to Nx and back is the
identity over the admitted profile, with Bool rows as explicit examples.

### TL-07. Define the functional runtime contract for state and training mode

- **Labels:** elixir, nx, design
- **Depends on:** TL-02

**Problem.** Generated PyTorch modules hold parameters and mutate buffers in
place. Elixir values are immutable. The notation requires that an alias is real
identity, that buffers persist, and that training mode is an explicit primitive.

**Scope.** Specify and document one calling convention:

```text
run(params, buffers, inputs, opts) -> {result, new_buffers}
opts: training (boolean), key (random key)
```

- `params` and `buffers` are maps keyed by canonical state ID.
- An alias resolves to its canonical ID, so shared weights are one map entry
  and gradients accumulate into it.
- Constants live in neither map and cannot be written.
- `new_buffers` holds every buffer, changed or not, so the caller can thread it.
- `requires_grad: false` parameters are excluded from differentiation.
- `persistent: false` buffers are excluded from saved state.

**Done when.** The contract is in `graph_notation.txt`, and TL-08 implements it.

### TL-08. Materialise graph state into Nx tensors

- **Labels:** elixir, nx
- **Depends on:** TL-06, TL-07

**Scope.**
- `Tensorloom.Nx.State.load/1` returns `{params, buffers, constants}` from a
  validated graph.
- Resolve aliases to canonical IDs.
- Preserve dtype and shape exactly, including zero-extent tensors.

**Done when.** A law states that loaded state has the declared shape and dtype
for every entry and that two aliases resolve to the same key. Mutation: a loader
that copies aliased data into a second entry must be rejected.

### TL-09. Graph interpreter skeleton with structured values and `call`

- **Labels:** elixir, nx
- **Depends on:** TL-08

**Problem.** An interpreter is the smallest executable backend and the easiest
to compare against the reference.

**Scope.**
- `Tensorloom.Nx.run/4` walks ordered ops and keeps an environment of values.
- Value expressions: references, literals, tuples, dictionaries.
- Ops: `identity`, `tuple`, `dict`, `getitem`, `call`.
- Region scoping: a region sees only its declared inputs.
- Unknown op: an `unsupported-operation` diagnostic naming the op ID. Never a
  crash and never a silent skip.
- Dispatch reads `priv/operations.json`, so the registry stays the one source
  of supported names. Add an `nx` entry to each op's `lowerings` as it lands.

**Done when.** A graph of only structural ops runs, and an unregistered op
returns the diagnostic.

### TL-10. Elementwise, comparison and logical kernels

- **Labels:** elixir, nx, ops
- **Depends on:** TL-09

**Scope.** `abs`, `add`, `sub`, `mul`, `div`, `neg`, `pow`, `exp`, `log`,
`sqrt`, `relu`, `sigmoid`, `tanh`, `maximum`, `minimum`, `eq`, `ge`, `gt`, `le`,
`lt`, `logical_and`, `logical_not`, `isneginf`, `where`, `masked_fill`, `cast`,
`clone`, `contiguous`.

**Points that need care.**
- Broadcasting aligns from the right, and extent 0 against extent 1 gives 0.
- The profile forbids implicit dtype promotion; mixed dtypes need `cast`.
- Integer division and `pow` with integer operands must match the reference.
- NaN and signed infinity results must match constructor for constructor.

**Done when.** The shape and dtype examples in `conformance.lawspec` for these
operations pass on the Nx backend.

### TL-11. Shape and layout kernels

- **Labels:** elixir, nx, ops
- **Depends on:** TL-09

**Scope.** `reshape`, `permute`, `transpose`, `slice`, `select`, `cat`, `stack`,
`pad`, `empty_sequence`.

**Points that need care.**
- `reshape` with `-1` and with zero extents, matching the rules already tested
  in `test/core_test.exs`.
- `slice` clips bounds the way Python slicing does.
- `cat` and `stack` over an empty sequence.

**Done when.** Output shapes equal `Tensorloom.Shape` inference for every
generated case, and values equal the reference.

### TL-12. Reduction and matrix-product kernels

- **Labels:** elixir, nx, ops
- **Depends on:** TL-09

**Scope.** `sum`, `mean`, `prod`, `var`, `amax`, `amin`, `amax_or_zero`,
`reduce_max`, `all`, `matmul`, `grouped_matmul`, `batch_count`.

**Points that need care.**
- Reductions over empty axes and over all axes keep the documented rank.
- `mean` of an empty tensor is NaN in the reference.
- `var` has biased and unbiased forms; BatchNorm uses both.
- `matmul` vector promotion and demotion, and batch broadcasting.

**Done when.** The reduction and matmul rows of the shape law pass, including
the six Bool-matmul regression rows.

### TL-13. Indexing and window kernels

- **Labels:** elixir, nx, ops
- **Depends on:** TL-11

**Scope.** `gather`, `index_rows`, `unfold`, `pool_values`, `pool_indices`,
`pool_divisor`, `causal_mask`.

**Points that need care.**
- `index_rows` with an out-of-range index is a diagnostic in the reference
  cases, not a wrapped or clamped lookup.
- Max pooling returns the first maximum on ties, as flattened indices.
- Average pooling divisors differ with and without padding inclusion, and under
  `ceil_mode`.

**Done when.** The expanded conv, max pool and average pool cases pass on Nx.

### TL-14. Control flow: `branch` and `loop`

- **Labels:** elixir, nx, ops
- **Depends on:** TL-09

**Scope.**
- `branch`: evaluate exactly one region. The predicate may be a Bool scalar or
  a rank-zero Bool tensor.
- Fixed-count `loop`: exactly that many applications; zero is the identity.
- Convergence `loop`: test before the first pass and after the last allowed
  pass; fail with `loop-budget` if the condition still holds.
- Structured loop state.

**Points that need care.** The interpreter can raise diagnostics freely. The
emitted compiled form in TL-19 cannot raise from inside a numerical definition,
so record here how `loop-budget` will be reported there.

**Done when.** The `ControlExecution` cases pass. Mutation: an interpreter that
evaluates both branch regions must be rejected, as it is for PyTorch.

### TL-15. Effects: buffer writes, training mode and randomness

- **Labels:** elixir, nx, ops
- **Depends on:** TL-07, TL-09

**Scope.**
- `copy_buffer` writes into `new_buffers`; later reads in the same run see the
  new value. Writes to parameters or constants stay rejected by validation.
- `training` reads `opts[:training]`.
- `rand_like` and `dropout` consume an explicit key and return it advanced
  (**verify** the Nx random API).
- `reciprocal_counter` and `require_batch` for BatchNorm.

**Points that need care.** PyTorch draws from a global stream and Nx from an
explicit key. Random streams will not match. Only mask-driven dropout can be
compared exactly; unseeded dropout is compared statistically or by shape.

**Done when.** `BatchState` cases pass, including successive updates and eval
mode. `DropoutExecution` passes for supplied masks.

### TL-16. Input guards and symbolic-dimension constraints

- **Labels:** elixir, nx
- **Depends on:** TL-09

**Problem.** Generated PyTorch modules call `guard_inputs` to check rank,
extents, shared symbols, dtypes and declared bounds. The Nx backend needs the
same checks with the same diagnostic codes.

**Scope.**
- Check inputs against graph input types before execution.
- Bind symbolic extents from actual shapes and check consistency.
- Discharge the constraints returned by `infer/2`.
- Return `symbolic-guard` and the existing wrong-rank and wrong-dtype codes.

**Done when.** The `WrongRank` and `WrongDtype` rejection cases pass on Nx.

### TL-17. Make the conformance law run against the Nx backend

- **Labels:** laws, nx, python
- **Depends on:** TL-09, TL-52, TL-53

**Problem.** The 114-case conformance domain is the oracle, and it lives in the
Python component. Python already calls Elixir through `scripts/graph.exs`.

**Scope.**
- Add a `run` action to `scripts/graph.exs`: graph plus inputs in, outputs and
  new buffers out.
- Add a third lowering constructor next to `Native` and `Expanded` in
  `python/laws/conformance.lawspec`, and the binding in `python/lawspec.edn`.
- The adapter in `law_native.py` returns Nx observations in the existing
  `Observation` shape. LawSpec keeps the comparison.
- Mark which case families do not apply: `SavedExport`, `CapturedExport` and
  the saved-conditional families are PyTorch export artifacts.
- Tensor transport: nested JSON lists are enough for these small cases, as
  long as values round-trip exactly (TL-52). TL-21 replaces it.
- Each Nx engine gets its own row in the tolerance table. Do not reuse the
  PyTorch rows by default; measure first.

**Done when.** `npm run verify` reports the Nx lowering as a separate column,
with each family passed, failed or declared not applicable. Land this early and
let TL-10 to TL-16 turn families green one at a time.

### TL-18. Library operations on Nx: expanded first, fused second

- **Labels:** elixir, nx, ops
- **Depends on:** TL-10, TL-11, TL-12, TL-13

**Problem.** The 13 library ops (`linear`, `softmax`, `attention`, `conv2d`,
`max_pool2d`, `avg_pool2d`, `layer_norm`, `batch_norm`, `embedding`, `dropout`,
`rnn_cell`, `gru_cell`, `lstm_cell`) already expand into primitives through
`Tensorloom.Library`.

**Scope.**
- Step one: run them by calling `expand/1` first. No new kernels.
- Step two: add fused Nx kernels where Nx has a direct operator, such as
  convolution and window reductions (**verify** names and padding semantics).
  Register these as a separate lowering so both are compared.
- Fully masked attention rows produce zero attention, not NaN.
- Stable softmax on large logits and empty axes.

**Done when.** `ModuleExecution`, `AttentionExecution`, `CellExecution`,
`EmbeddingExecution` and `SoftmaxBoundaries` pass for the expanded Nx lowering.
Fused kernels pass the same cases within the dtype tolerances.

### TL-19. Emit an Elixir module instead of interpreting

- **Labels:** elixir, nx, compiler
- **Depends on:** TL-14, TL-15, TL-18

**Problem.** The interpreter re-walks the graph on every call and cannot be
compiled or differentiated by Nx's numerical-definition machinery.

**Scope.**
- `Tensorloom.compile(graph, target: :nx)` returns Elixir source for a module
  exposing `run/4` from TL-07 and `init/0` returning initial state.
- Straight-line ops emit as numerical definitions. `branch` and fixed loops use
  the corresponding in-definition control flow (**verify**).
- Guards from TL-16 run outside the compiled body.
- The convergence loop keeps a host-side fallback, or returns a status value
  the wrapper turns into `loop-budget`.
- Emitted source is formatted and contains no inlined weights.

**Done when.** Emitted modules pass the same conformance column as the
interpreter, and the two agree exactly on every case.

### TL-20. Gradients on the Nx backend

- **Labels:** elixir, nx
- **Depends on:** TL-19

**Problem.** The conformance observations include gradients. The demo's own
check is a weight gradient of `[[3.0, 4.0]]`.

**Scope.**
- `grad/5`: gradient of a scalar function of the result with respect to
  `params`, through Nx's automatic differentiation (**verify**).
- Frozen parameters receive no gradient.
- Aliased parameters receive one accumulated gradient.
- Embedding gradients, including `padding_idx`.
- Extend the adapter in TL-17 to return gradient observations.

**Done when.** Gradient observations pass for every applicable family. The
`DuplicateParameter` mutation is rejected on Nx. `examples/demo.exs` gains an
Nx section that prints the same three results as the PyTorch path.

---

## M2. Scale: weights, format, devices, speed

### TL-21. Store weights outside the graph JSON

- **Labels:** format, python, elixir
- **Depends on:** TL-08

**Problem.** `capture.py` writes `tensor.detach().tolist()` into each state
entry, and `compile_source` pastes that list into generated Python. This works
for three parameters and fails for a real checkpoint in size, parse time and
float round-tripping.

**Scope.**
- A state entry carries either inline `data` (small fixtures, tests) or a
  `store` reference: file name, tensor key, dtype, shape, byte length, hash.
- Use safetensors as the file format. It holds raw tensors and executes no code
  on load.
- Python writer in capture. Elixir reader into Nx (**verify** that a maintained
  Elixir safetensors reader exists; otherwise write a small parser).
- Validation checks shape and dtype against the header without loading data.
- Aliases stay in the graph and never duplicate bytes.

**Done when.** A law states that capture followed by load yields bit-identical
tensors for every admitted dtype, including NaN payloads, infinities and
zero-extent tensors. The MLP fixture exists in both inline and stored forms.

### TL-22. Graph format version 2 and a migration path

- **Labels:** format
- **Depends on:** TL-21

**Problem.** `validate/1` rejects anything but `version: 1`. External weights,
wider dtypes and a provenance block all change the format.

**Scope.**
- Define version 2. Keep reading version 1.
- A pure `upgrade/1` from 1 to 2.
- A manifest block: source, capture method, tool versions, weight file hashes.
- Update `graph_notation.txt`.

**Done when.** A law states that upgrading a version 1 graph preserves the
inferred result type and all state identities.

### TL-23. Replace the per-call subprocess bridge

- **Labels:** infra, python, elixir
- **Depends on:** none

**Problem.** Python's `elixir()` helper starts `mix run` once per call, and
Elixir's compiler starts a Python process once per call. Each pays a runtime
start-up. The conformance suite and any real import make thousands of calls.

**Scope.**
- A long-lived worker on each side speaking line-delimited JSON over standard
  streams, or one Elixir process serving all validator requests in a test run.
- Same diagnostics, same exit behaviour on failure.
- Keep the one-shot path for the command-line scripts.

**Done when.** A full `npm run verify` makes one Elixir start-up per component,
and wall time is recorded before and after.

### TL-24. Widen the tensor profile: half precision and other integer widths

- **Labels:** profile, elixir, python
- **Depends on:** TL-06

**Problem.** `type!/2` admits Float32, Float64, Int64 and Bool. Published
checkpoints commonly use half precision, and captured graphs use 32-bit
integers and unsigned bytes.

**Scope.**
- Admit Float16 and BFloat16, Int32, Int8 and UInt8 where both backends
  support them (**verify** Nx coverage per type).
- Per-dtype conformance tolerances in the law, alongside the existing two.
- Decide whether the IR gains promotion rules or keeps explicit casts and
  makes capture insert them. Record the decision.

**Done when.** The shape and dtype law covers every admitted dtype, and each
kernel family has at least one case per new dtype.

### TL-25. Device placement in the profile

- **Labels:** profile, design
- **Depends on:** TL-07

**Problem.** Every tensor type has a `device` field and validation rejects all
values but `cpu`. On Nx, placement is a property of the backend chosen by the
caller, not of each tensor in the graph.

**Scope.**
- Decide: the graph records the capture-time device as metadata, and the Nx
  backend ignores it in favour of the caller's backend. Or the graph keeps
  device as a type and gains transfer ops.
- Capture from a model on an accelerator moves it to CPU first, with a recorded
  note, or fails. Choose one.
- A conformance run on an accelerated Nx backend when one is available.

**Done when.** The decision is recorded and a model captured on CPU runs
unchanged on an accelerated Nx backend.

### TL-26. Compilation and caching for symbolic dimensions

- **Labels:** nx, performance
- **Depends on:** TL-19

**Problem.** Graph extents may be symbolic, such as a batch size. Nx compiles
per concrete shape, so each new size compiles again.

**Scope.**
- Cache compiled functions by concrete input shape.
- Document the cost and offer an option to pad to bucketed sizes.
- Benchmarks: interpreter, emitted module on the default backend, emitted
  module on an accelerated backend, PyTorch. Store results as an artifact.

**Done when.** A second call at a seen shape does not recompile, and the
benchmark table is in the docs for the MLP and the convolution fixture.

---

## M3. Capture breadth

The rule for M3: stop mapping `torch.nn` modules one at a time. Capture at the
level of PyTorch's core ATen operators and let layers fall out.

### TL-27. Capture through `torch.export` with decompositions to core ATen

- **Labels:** capture, python, design
- **Depends on:** none

**Problem.** `capture.py` matches about a dozen module classes by `isinstance`
and maps 37 ATen names. Each new layer type needs new code. Export with
decompositions lowers an exportable model to a fixed core operator set of
roughly two hundred ops (**verify** the count and the API for the pinned
PyTorch version).

**Scope.**
- A third capture method, explicit like the other two, with no fallback.
- Run decompositions to the core set, then map each node through the registry.
- Keep `source` stack traces and module paths as metadata so diagnostics point
  at user code.
- Record the trade-off: this path loses layer-level structure. Decide whether
  to recover it by pattern-matching into library ops (the inverse of `expand`)
  or to keep module boundaries as `call` regions.
- The existing FX path stays for readable, layer-level graphs.

**Done when.** Every model in the current conformance suite captures through
the new method and passes on both PyTorch lowerings.

### TL-28. Coverage report: which ops does this model need?

- **Labels:** capture, tooling
- **Depends on:** TL-27

**Problem.** Capture stops at the first unsupported op. Planning M3 and M4
needs the whole list at once.

**Scope.**
- `python -m tensorloom.cli coverage MODEL` runs export and prints every core
  op used, its count, and whether the registry has it for each lowering.
- Machine-readable output.
- Run it over the M4 target models and commit the result as the M3 work list.

**Done when.** The report exists for each M4 target and M3 issues are
reprioritised from it.

### TL-29. A per-operation law template

- **Labels:** laws, tooling
- **Depends on:** TL-04, TL-17

**Problem.** The current law enumerates hand-built cases per layer family.
Adding a few hundred ops that way does not scale, and it invites writing the
case to fit the code.

**Scope.**
- One generic law: for every registered op and every generated valid argument
  set, each lowering agrees with the PyTorch reference in shape, dtype, values
  and gradients.
- Argument generators derived from the registry signature, bounded in rank and
  extent as the shape law is now.
- Each op must name at least one invalid argument set with its diagnostic.
- The comparator comes from the op's numeric class (TL-54) and inputs from its
  declared domain (TL-55).
- A scaffold command that creates the registry entry, generator stub and
  adapter stub for a new op.

**Done when.** Three existing ops are migrated to the template, and adding an
op touches the registry, one kernel per backend and no test code.

### TL-30. Operations batch: activations and elementwise math

- **Labels:** ops
- **Depends on:** TL-29

**Scope.** GELU in both forms, SiLU, ELU, leaky ReLU, hard variants, softplus,
`erf`, `sin`, `cos`, `rsqrt`, `reciprocal`, `clamp`, `floor`, `ceil`, `round`,
`sign`, `log1p`, `expm1`, `log_softmax`, remainder and floor division, bitwise
and remaining logical ops.

**Done when.** Each passes the template law on PyTorch and Nx.

### TL-31. Operations batch: tensor creation and shape arithmetic

- **Labels:** ops, capture
- **Depends on:** TL-29

**Problem.** Capture rejects any shape expression that is not a plain
identifier with `unsupported-symbolic-expression`. Real graphs compute with
shapes: `x.shape[0] * 2`, `arange(seq_len)`.

**Scope.**
- Creation ops: `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, and their
  `_like` forms.
- Symbolic integer values and arithmetic on them as first-class graph values.
- `expand`, `repeat`, `tile`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`,
  `view` forms, `chunk`, `split`, `flip`, `roll`, `triu`, `tril`.

**Done when.** A positional-encoding module that builds its table from the
input length captures and passes.

### TL-32. Operations batch: indexing and scatter

- **Labels:** ops
- **Depends on:** TL-29

**Scope.** Advanced indexing with tensor indices, `index_select`, `index_put`,
`scatter`, `scatter_add`, `masked_select` (data-dependent shape; decide to
reject), `topk`, `sort`, `argsort`, `argmax`, `argmin`, `cumsum`, `nonzero`
(data-dependent; reject with a clear diagnostic).

**Done when.** Each fixed-shape op passes the template law. Each data-dependent
op returns a named diagnostic.

### TL-33. Operations batch: convolution and resampling

- **Labels:** ops
- **Depends on:** TL-29

**Scope.** Convolution in one and three dimensions, transposed convolution,
non-zero padding modes, adaptive pooling, pooling in one and three dimensions,
average pooling with dilation, `interpolate` in nearest, bilinear and bicubic
modes with both corner conventions, pixel shuffle.

**Points that need care.** Symbolic spatial extents are currently rejected by
shape inference. Either admit them or require concrete spatial sizes and say so
in the diagnostic.

**Done when.** Each passes the template law, with the corner-alignment cases as
explicit examples.

### TL-34. Operations batch: normalisation

- **Labels:** ops
- **Depends on:** TL-29

**Scope.** GroupNorm, InstanceNorm, BatchNorm in one and three dimensions,
RMS-style normalisation, weight normalisation and spectral normalisation as
captured parametrisations.

**Done when.** Each passes the template law in training and eval modes, with
buffer updates compared.

### TL-35. Attention modules and positional schemes

- **Labels:** ops, capture
- **Depends on:** TL-30, TL-31

**Scope.**
- `MultiheadAttention` and the built-in encoder and decoder layers, captured
  through decomposition.
- Key padding masks combined with attention masks.
- Grouped-query attention in the expanded lowering, which is rejected today.
- Rotary and relative position schemes as they appear in target models.
- `einsum`, by decomposition or as a registry op.

**Done when.** A two-layer encoder built from PyTorch's own layers captures and
agrees on outputs and gradients.

### TL-36. Functionalise in-place operations and capture buffer mutation

- **Labels:** capture
- **Depends on:** TL-27

**Problem.** Capture rejects in-place activations and in-place dropout, and the
export path raises `unsupported-mutation` whenever the graph signature reports
a buffer or input mutation.

**Scope.**
- In-place ops on intermediate values become their pure forms.
- Buffer mutations reported by export become explicit `copy_buffer` ops in
  effect order.
- Input mutation stays rejected.

**Done when.** A model using in-place ReLU and BatchNorm in training mode
captures through the export path and matches state updates.

### TL-37. Multi-layer and bidirectional sequence modules

- **Labels:** capture, ops
- **Depends on:** TL-27

**Problem.** Sequence capture supports one layer and one direction.

**Scope.** Stacked layers, both directions, inter-layer dropout, projection
size, batch-first layout, packed sequences (decide to reject).

**Done when.** A two-layer bidirectional LSTM agrees on outputs, final states
and gradients.

### TL-38. Lifted constants, partial parameter views and unusual state

- **Labels:** capture
- **Depends on:** TL-21, TL-27

**Problem.** The comparison doc lists storage views that share part of a
parameter as a limitation. Real models also register tensors in ways the
current state walker does not see.

**Scope.**
- Constants lifted by export, stored through TL-21.
- Tied weights that are views or transposes of another parameter, such as tied
  input and output embeddings.
- Parametrisations, parameter lists and dictionaries.

**Done when.** A language-model head tied to its embedding captures with one
parameter and one gradient.

---

## M4. Real published models end to end

Each target is a published checkpoint, imported with weights, running on Nx,
compared against PyTorch on fixed inputs. Run TL-28 on each first.

### TL-39. Whole-model conformance law and a layerwise divergence tool

- **Labels:** laws, tooling
- **Depends on:** TL-17, TL-21, TL-52

**Problem.** Per-op agreement does not imply whole-model agreement. Rounding
accumulates across depth, and one wrong op is hard to find from final logits.

**Scope.**
- A law over a registered list of models and seeded inputs: Nx outputs agree
  with PyTorch within a stated tolerance per model. The tolerance is declared
  per model and justified, not tuned until green. TL-56 defines how it is
  derived and adds the reference-fed comparison mode.
- A tool that runs both backends, compares every intermediate value by graph
  ID, and reports the first op whose error exceeds its tolerance.

**Done when.** The MLP fixture is the first registered model, and the tool
locates a deliberately broken kernel in a ten-op graph.

### TL-40. Target 1: a residual convolutional classifier

- **Labels:** model
- **Depends on:** TL-33, TL-34, TL-36, TL-39

**Scope.** A standard 18-layer residual network with published ImageNet
weights. Inference, eval mode, batch of fixed images.

**Done when.** Logits agree within the declared tolerance and the top five
classes match on the test images.

### TL-41. Target 2: a small vision transformer

- **Labels:** model
- **Depends on:** TL-35, TL-39

**Scope.** A tiny or small patch-based vision transformer with published
weights. This exercises patch embedding, attention, GELU, LayerNorm and
learned position embeddings.

**Done when.** Logits agree within the declared tolerance.

### TL-42. Target 3: a small text transformer

- **Labels:** model
- **Depends on:** TL-35, TL-38, TL-39, TL-43

**Scope.** One encoder-only and one decoder-only model at the smallest
published size. Tied embeddings, causal masking, key padding masks.

**Done when.** Hidden states and logits agree on fixed token inputs, and greedy
decoding of a fixed prompt yields the same tokens for the decoder model.

### TL-43. Pre-processing and post-processing outside the graph

- **Labels:** model, elixir
- **Depends on:** none

**Problem.** A model is not usable without its tokenizer or image transform,
and neither is part of the captured graph.

**Scope.**
- Tokenizers: load the published tokenizer definition in Elixir (**verify** the
  available Elixir binding).
- Images: resize, crop, normalise, with the interpolation mode pinned to the
  reference.
- Record the pre-processing configuration in the artifact manifest.
- A law that token IDs and normalised pixel tensors match the reference for a
  fixed corpus.

**Done when.** TL-40 and TL-42 run from raw image and raw text.

### TL-44. Fine-tuning smoke test on Nx

- **Labels:** model, nx
- **Depends on:** TL-20, TL-40

**Scope.** Take an imported model, run a few optimiser steps on a small task in
both frameworks from the same weights and data order, and compare the loss
curve and the updated parameters. Include a BatchNorm model so buffer threading
from TL-07 is exercised in training mode.

**Done when.** Parameters after N steps agree within a declared tolerance, and
the doc states which N and why.

---

## M5. The arXiv front door

### TL-45. Resolve an arXiv ID to code and weights

- **Labels:** import, design
- **Depends on:** none

**Problem.** arXiv has no model artifacts. Something has to map a paper to a
repository and a checkpoint.

**Scope.**
- Primary source: model hubs that tag checkpoints with arXiv IDs (**verify**
  the query interface and its terms of use).
- Secondary source: a repository-owned mapping file for papers that need a
  manual entry, with the code revision pinned by commit hash.
- When a paper maps to several checkpoints, list them and require a choice. Do
  not pick one silently.
- When nothing is found, say so and exit. Do not guess from the paper text.

**Done when.** The three M4 targets resolve from their arXiv IDs to pinned
revisions.

### TL-46. Run untrusted model code in a sandbox

- **Labels:** import, security
- **Depends on:** TL-45

**Problem.** Capturing a model means importing and executing the authors'
Python. Pickle-format checkpoints execute arbitrary code on load. An import
command that takes an identifier from the internet runs code from the internet.

**Scope.**
- Capture runs in a container with no network after the download step, a
  read-only source tree, no host credentials and resource limits.
- Accept safetensors checkpoints by default. Pickle checkpoints need an
  explicit flag and are loaded in weights-only mode.
- Remote code execution flags on hub loaders stay off unless explicitly set.
- Only the artifact from TL-47 leaves the sandbox.

**Done when.** A test repository that tries to read a host file and open a
socket during import fails to do either, and the import reports it.

### TL-47. A packaged model artifact

- **Labels:** format, import
- **Depends on:** TL-22

**Scope.** One directory or archive containing:
- `graph.json` at format version 2.
- Weight files with hashes.
- Pre-processing configuration.
- A manifest: arXiv ID, source repository and revision, checkpoint identity,
  licence, tool versions, capture method, the coverage report, and the
  whole-model conformance result with its tolerance.
- Reference input and output vectors for local verification (TL-57).

**Done when.** Elixir can load the artifact and run the model with no Python
installed. A law states that loading rejects any artifact whose hashes do not
match its manifest.

### TL-48. The import command

- **Labels:** import, elixir
- **Depends on:** TL-45, TL-46, TL-47

**Scope.**

```bash
mix tensorloom.import arxiv:NNNN.NNNNN --checkpoint NAME --out models/name
```

- Steps: resolve, download, sandboxed capture, weight extraction, conformance
  run, artifact write, Elixir module emit.
- Each step reports separately. A failed conformance run writes no artifact
  unless forced, and a forced artifact is marked unverified in its manifest.
- Python is needed at import time only.

**Done when.** The three M4 targets import with one command each.

### TL-49. Actionable failure reports

- **Labels:** import, tooling
- **Depends on:** TL-28, TL-48

**Problem.** Most first attempts on a new paper will fail on unsupported ops or
unexportable code. The failure should say what to do next.

**Scope.**
- Unsupported ops: the full coverage report, with user-code locations.
- Export failures: the offending construct and source line, classified as
  data-dependent control flow, custom autograd, native extension or other.
- Conformance failures: the first diverging op from TL-39.
- An option to write the report in a form ready to paste into an issue.

**Done when.** Each failure class has a fixture model and a snapshot of its
report.

### TL-50. Licence and provenance handling

- **Labels:** import, docs
- **Depends on:** TL-47

**Scope.**
- Record the code licence and the weight licence separately; they often differ.
- Refuse to write an artifact when no licence is found, unless overridden.
- Carry attribution text into the artifact.

**Done when.** The manifest for each M4 target shows both licences and their
sources.

### TL-51. Documentation: an import walkthrough and a support matrix

- **Labels:** docs
- **Depends on:** TL-48

**Scope.**
- A tutorial from arXiv ID to a prediction in an Elixir session.
- A support matrix generated from the registry: op by lowering, with the
  conformance status of each.
- A list of imported and verified models with their tolerances.
- A plain statement of what will not import and why.

**Done when.** A reader with Elixir installed and no PyTorch knowledge can run
an already-imported artifact, and a reader with both can import a new one.

---

## Deferred tooling: typespecs and dialyzer

**Decision (2026-11-30).** Do not adopt "every public function has a `@spec`"
or a dialyzer gate yet. `lib/` has no `@spec` lines today. `CLAUDE.md` carries
one "Not in force until TL-60" line under "Conventions" that points here.

**Why wait.** The public types are about to change. The Nx backend adds tensor
values, a state contract and a second compile target. Specs written now would
describe the JSON-map API alone and be rewritten within one milestone.

**When to start.** Cut TL-60 when both of these have merged:

- TL-19, the emitted Nx module. The runtime contract from TL-07 is then fixed
  in code.
- TL-20, gradients. The last public entry point of the backend then exists.

**Start earlier if** either of these happens first:

- Code outside this repository begins calling the Elixir API. The import
  command (TL-48) and the artifact loader (TL-47) are the first such callers,
  so TL-60 must be finished before M5 regardless.
- A defect reaches review that a type check would have caught, such as a
  diagnostic returned in the wrong shape or a state map keyed inconsistently.
  Record the instance in the issue.

**Do not start because** an unrelated change touched a function. Until TL-60,
a contributor may add a `@spec` to a new function and must not retrofit others.

### TL-60. Add typespecs and a dialyzer gate

- **Labels:** elixir, infra, process
- **Depends on:** TL-01, TL-19, TL-20

**Scope.**
- Name the shared types once, each with a `@typedoc`: graph, region, value
  expression, value type, tensor type, state entry, operation, diagnostic,
  the `{:ok, _} | {:error, [diagnostic]}` result, and the Nx runtime's params,
  buffers and options.
- The JSON-map value model stays (`ref:DEC-graph`). Types describe string-keyed
  maps; this issue does not introduce structs.
- A `@spec` on every public function in `lib/`, written against those types.
  `term()` only where the module cannot know the shape.
- Add dialyzer as a development dependency, with the PLT cached in CI.
- Exclude compiler-owned code under `generated/` and `test/support/`.
- Roll out in two steps: reporting only, then blocking once the baseline is
  zero warnings. No ignore file without a recorded reason per entry.
- Update `CLAUDE.md`: replace the "Not in force until TL-60" line with the
  rules themselves and add the dialyzer command to the gates.

**Done when.** Dialyzer runs clean and blocking in CI, every public function in
`lib/` has a spec, and `CLAUDE.md` states both rules as in force.

---

## Open questions to settle before cutting these

1. **Interpreter or emitter first?** This backlog does the interpreter first
   (TL-09) because it is easier to compare. Going straight to the emitter
   (TL-19) saves one layer and delays the first green conformance column.
2. **Core ATen capture versus layer-level capture.** TL-27 trades readable,
   layer-shaped graphs for coverage. If inspectable architecture graphs are the
   main value, the pattern-matching half of TL-27 becomes a milestone of its own.
3. **Nx alone or Nx plus Axon?** This backlog targets plain Nx functions. An
   Axon target would give users a familiar training API and adds a second
   emitter.
4. **Does the Nx backend replace the PyTorch backend's role as the default
   compile target, or sit beside it?** TL-02 should say.
