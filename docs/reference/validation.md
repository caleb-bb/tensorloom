---
id: tensorloom.validation
kind: reference
title: Automated validation and review status
---
# Automated validation and review status

Validation date: 2026-10-26, for the fresh-checkout reproduction below. The
LawSpec case counts were updated on 2026-12-02 for TL-52 and on 2026-12-03 for
TL-27. Toolchain: Python 3.13.15, PyTorch 2.14.1,
pytest 8.4.2, Hypothesis 6.170.12, Elixir 1.20.4, Erlang/OTP 29 and StreamData
1.4.0. Generation uses the published LawSpec 0.31.0 npm release;
`package-lock.json` fixes its dependencies and integrity hashes. No sibling
checkout is required. See ref:DEC-compiler, ref:DEC-law-owned-conformance,
ref:DEC-build-artifacts and ref:DEC-core-aten-capture.

Run `npm run verify` after setup in README.md. This checks definitions,
generates and runs both independently built LawSpec components, then runs
Canon review status (`ricestax canon vet`) and validation (`ricestax canon check`).
The released LawSpec 0.31.0 CLI does not include the development checkout's
`project status`/`project validate` wrappers. `scripts/verify.mjs` composes the
released tools directly and writes `artifacts/verification-summary.json`.
`lawspec.edn` owns frontend contracts;
`python/lawspec.edn` owns backend conformance. Examples, properties and finite
exhaustive checking are selected explicitly; mandatory definition validation
remains independent. No solver or proof checker is selected.

Fresh-checkout reproduction was checked from a source-only copy outside the
project directory, with no sibling repositories, generated outputs, local
ownership manifests, virtual environment or installed dependencies. The README
commands `npm ci`, `mix local.hex --force`, `npm run setup` and `npm run demo`
passed. The demo checked Elixir-to-PyTorch output and gradients, both FX
lowerings, and saved export reload; `mix test` passed all 211 cases. All 57
compiler-owned files are excluded from the Git index. Local ownership metadata
is recreated alongside ignored outputs rather than tracked separately.

The Python suite is generated from `python/laws/conformance.lawspec` and the
shared `laws/tolerance.lawspec`. The fresh LawSpec CLI run on 2026-12-08 passed
all 734 native cases, 680 for conformance and 54 for tolerance. LawSpec ran the
two units as separate pytest invocations with one report each;
`artifacts/verification-summary.json` counts only the newest report, so it
shows 680 for this component:

- 220 finite execution cases. 114 cover the former numerical, gradient, state,
  identity, train/eval, capture, rewrite, control-flow and saved-export matrix.
  The other 91 are for capture method `core_aten` (ref:DEC-core-aten-capture).
  They run every model that is captured from a PyTorch module, in eval mode or
  without buffer mutation, through it. They add a tuple input beside an input
  named like one of its components, a nested conditional, a dictionary input
  with a dynamic batch, BatchNorm feeding another module, and an input
  returned unchanged. Five models must be refused; for the two that write
  their input, the caller's example must be unchanged afterwards. The last
  15 (TL-75) capture `add` and `sub` with `alpha` through each capture
  method, which must refuse `alpha` other than 1 and run `alpha=1`, and three
  FX calls that must be refused: `div` with a `rounding_mode`, and `relu`
  with `inplace=True` and with `inplace=1`.
- Five finite mutation cases. Checked comparison must reject reversed masks,
  duplicated shared parameters, biased running variance, both-branch execution
  and a capture that drops `alpha` instead of refusing it. Five more cases
  require each mutant whose witness is a refusal to run to completion.
- 162 independently known shape/dtype examples: the former 156 inputs plus six
  empty/nonempty Bool-matmul regressions exposed during migration.
- 31 shape boundary cases, one bounded Hypothesis property and one replay slot.
- 226 coverage cases. Each of the 220 execution cases and five mutation cases
  is judged under a tolerance-table row that exists, and a comparison at a
  level without rows is rejected.
- 29 capture-structure cases. For 18 models, the method, modes, input and
  output names, module regions and whole library layers that `core_aten`
  records agree with facts derived from the PyTorch module without capturing
  it; one known-answer row fixes the nested model's facts. Five deliberate
  capture defects each pass their witness without the defect and are rejected
  with it: a library layer lowered to primitives, flattened module regions,
  dropped output names, the export method run in place of `core_aten`, and
  only one mode captured.
- 54 tolerance cases from `laws/tolerance.lawspec`. The table's tolerances are
  nonnegative. Every value is close to itself under every row. Closeness is
  measured against the reference and is not symmetric. A finite value is never
  close to NaN or an infinity, and a key without a row admits nothing. The
  earlier comparison law for NaN, signed infinities and unequal lengths moved
  here. Six deliberate comparator defects must each break a fixed witness.

Replay slots are reported separately from ordinary examples; they do not imply
new input coverage. Numerical observations contain every output, gradient and
state entry. Checked LawSpec definitions compare shape, dtype, structure and
identity facts exactly, and samples under the tolerance table
(ref:DEC-tolerance-policy), whose integer and boolean rows are exact.
Native adapters construct fixtures and return observations; they contain no
conformance assertions. The old handwritten pytest files and coarse cached
Boolean probes are removed. [Conformance ownership](law-owned-conformance.md)
maps every former test family and explains the tool-boundary assessment.

On 2026-12-08 the Elixir LawSpec runner had 280 native cases for exact shape
models, JSON, ordered wiring, permutations, interfaces, expansion stability,
compatible resolution, the refusal of attributes no kernel honours (36 of
them, including one deliberate validation defect, `laws/attributes.lawspec`)
and the shared tolerance unit (54 of them). Supplementary ExUnit tests cover diagnostics, constructive shape
properties, pure parallel regions, mutation permissions and buffer-preserving
collapse. These supplement rather than replace executable contracts.

The bounded shape generator and its shrinking remain inside declared LawSpec
types: rank at most four, source extents at most eight, target extents minus one
through eight. Inputs come from the reference domain rather than the compiler.
Intentional incompatibilities have rejection outcomes. Generator exhaustion
would remain incomplete evidence. Finite execution covers the declared case
matrix and seeded fixtures; it is not a proof over all tensors or models.
The native PyTorch reference and native codecs remain explicit trust boundaries.

The migration exposed two useful boundaries: ordinary recursive Python fallback
comparison exceeded the host stack, so the contract uses existing finite
sequence iteration; unbounded shape types admitted impossible host extents, so
the shape domain is now declared explicitly. Generated boundaries then exposed
PyTorch's empty Bool-matmul behavior, which inference now preserves. No LawSpec
compiler change or Ironframe/LawTwin integration is required for this suite.

**Human review is pending.** Canon material is ingested as pending; no verdict is
forged. Strict Canon checking and the aggregate verification exit status
remain nonpassing while sign-off is pending, independently of executable-check
outcomes. The verification script returns 2 for that review condition and keeps
reports in ignored `artifacts/` and `.lawspec/` directories. Regenerate reports
for the current checkout rather than treating an old result as current proof.
