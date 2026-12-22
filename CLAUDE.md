<!--
Maintainer notes (HTML comments are stripped before injection).
Drafted and self-reviewed 2026-11-30. Policy choices reviewed by the
maintainer the same day. Independently reviewed in PR #65.
Gates executed 2026-11-30 in a cloud session (Erlang/OTP 29.1, Elixir 1.20.4,
Node 22.23.5): setup, format check, compile, verify, mix test and demo.
Both LawSpec components passed, mix test passed 211, the demo passed, and
verify exited 1 because the Canon CLI segfaulted.
-->

# CLAUDE.md — Operational Contract for Tensorloom

Rules for every task. `README.md` covers setup and the API; `graph_notation.txt`
covers semantics. Read both first.

## Backlog

- The work is tracked as GitHub issues. `TL-nn` is issue `#nn`, and the issue
  is the only current text. Issue #56 is the index: milestones and dependency
  waves. `docs/explanation/nx-import-issues.md` is a short overview.
- Read the issue you are working on and the issues it depends on.
- **Passes** means: agrees with the PyTorch reference under the conformance
  law, on every lowering and engine the issue covers.
- **verify** in an issue marks an external claim nobody has checked. Check it
  before relying on it.
- Label `decision`: propose the decision-record text and wait for approval
  before writing code.
- An assigned issue pre-approves the changes its scope names.

Decided by the maintainer on 2026-11-30:

1. Capture at core-ATen level (TL-27).
2. Emit plain Nx first; an Axon model is the next target (TL-62, TL-63).
3. Nx sits beside PyTorch. PyTorch stays the reference, and the graph format
   stays backend-neutral so other target languages can follow (TL-02).
4. Capture training mode as well as eval (TL-27, TL-36).
5. Docker is the sandbox for untrusted model code (TL-46).
6. Paper code must run on the pinned PyTorch version (TL-46).
7. Compile by tracing the interpreter. If that fails, stop and ask (TL-19).
8. Each kernel issue brings an executed per-op law (TL-29); the Nx conformance
   column starts empty and grows issue by issue (TL-17).

## Authority

- `canonical_decisions.yaml` is normative. Decisions are cited as `ref:` plus
  the decision ID.
- Laws, notation, docs and code must agree with it and with each other. On any
  disagreement, stop and flag it. Do not pick a side silently.
- If this file contradicts the code or scripts, stop and flag that too.
- A *Provisional* note is binding until its end condition is met. If the
  condition is met and the note is still here, flag it.

## Layout

| | Elixir frontend | Python backend |
|---|---|---|
| Manifest | `lawspec.edn` | `python/lawspec.edn` |
| Laws | `laws/*.lawspec` | `python/laws/conformance.lawspec` and the shared `laws/tolerance.lawspec` |
| Adapters | `lib/tensorloom/law_adapters.ex` | `python/tensorloom/law_native.py`; types in `law_domain.py`; generators in `law_generators.py` |
| Other authored tests | `test/core_test.exs` | none — do not add pytest files |

- Each function and data type a law declares is bound to authored code under
  `:native-bindings` in its manifest. A new one needs a binding there.
- `lawspec.edn` lists its law files by name under `:sources`. A new Elixir law
  file is not checked until it is added there. The Python manifest takes the
  whole `laws` directory and `../laws/tolerance.lawspec`.
- `priv/operations.json` is the only list of operations. Both runtimes read it.
- Build output, git-ignored — never edit or commit, and never put authored
  code there: `generated/`, `test/support/`, `test/*_lawspec_test.exs`,
  `python/lawspec_generated/`, `python/lawspec_tests/`, `artifacts/`,
  `.lawspec/`.

## Order of work

For any behaviour change, follow
[`docs/how-to/law-first-contribution.md`](docs/how-to/law-first-contribution.md):
law and bounded domain, generate, adapter, implementation, gates. A new law
also gets a mutation that it must reject: the mutation's law-file part is
written with the law, before the review stop, and its defect is injected after
the implementation. The page says how on each side. Three of its rules hold
for every task:

- Stop after writing or extending the law, for review of the law diff, unless
  told to proceed.
- The adapter rule: an adapter builds inputs, calls the public API and returns
  observations. No assertions, no boolean verdicts, no fixture narrower than
  the law's title.
- Copy LawSpec syntax and `prelude.` names from an existing `.lawspec` file,
  never from memory.

## Red suite

1. The law is right per the decisions and notation → fix the implementation.
2. The user changed the contract → change the law first, then the code. Say so
   in the PR.
3. Otherwise → stop and ask. Loosening anything to reach green is this case.

## Gates

The gates are the steps of `.github/workflows/ci.yml`, job `gates`. It runs on
every push to any branch and on every pull request. Run the same steps by hand
before every push.

Fresh checkout (Node ≥ 22, uv, and the versions in `.tool-versions`):
`npm ci`, `mix local.hex --force`, `npm run setup`. On Linux, first set
`TENSORLOOM_LAWSPEC_NODE` and `TENSORLOOM_CANON_NODE` to a Node 24 binary (see
below): setup runs LawSpec too. The maintainer's "Tensorloom" cloud environment
has a setup script that does this; it is not in the repository yet (TL-59).

```bash
mix format --check-formatted
mix compile                    # Python calls the dev build with --no-compile; verify also compiles first
npm run verify                 # compiles, regenerates, runs both LawSpec components, then Canon; about 8 minutes
mix test                       # adds the authored ExUnit tests
npm run demo
```

- `npm run verify` exits **0** (all passed), **2** (executable checks passed,
  Canon review pending) or **1** (anything else). CI treats 0 and 2 as passing
  and fails on 1.
- Every run writes `artifacts/verification-summary.json`. Its `outcome` says
  which case happened: `passed`, `canon-review-pending`, `compile-failed`,
  `definitions-failed`, `generation-failed`, `tests-failed`, `canon-crashed`
  or `canon-unexpected-status`. Verify also prints `verify outcome: …` last.
- Case counts are in the summary under `components.<name>.cases` (total,
  passed, failed, skipped), counted from LawSpec's per-case reports in
  `.lawspec/reports/` and `python/.lawspec/reports/`. CI writes them to the job
  summary. `artifacts/*-native.json` lists the laws that ran, not cases.
- LawSpec runs under the Node that `TENSORLOOM_LAWSPEC_NODE` names, and Canon
  under the Node that `TENSORLOOM_CANON_NODE` names; each falls back to the
  Node running the script. LawSpec's Node covers `npm run setup`,
  `npm run generate` and `npm run verify`; verify prints
  `LawSpec runs under Node …` and records it in the summary under
  `lawspec.node`. CI sets both to Node 24; everything else runs under Node 22.
  On Linux, set both to a Node 24 binary before running the gates by hand.
- **Where Canon crashes** (outcome `canon-crashed`), both components printed
  `<component>: LawSpec native execution passed (N cases)` and verify exits 1.
  That counts as: LawSpec passed, Canon not run. You may push. CI shows this
  as a failed `npm run verify` step and still runs the later steps. Say so in
  the PR. A change to `docs/`, `canonical_decisions.yaml` or
  `canonical_refs.yaml` is then unchecked by Canon; say that too.
- Any other exit 1 is a failure. Use the Red suite rules.
- CI uploads `verification-reports`: the native reports, the summary, the
  Canon logs and LawSpec's per-case reports. It also prints the Canon logs in
  the job log: `canon check` exits 1 both for pending review and for findings.
- `npm run verify -- --cached` is for iterating. Report a fresh run.
- Invoke the tools through the npm scripts, or as
  `node node_modules/lawspec/bin/lawspec.mjs` and
  `node node_modules/ricestax/bin/ricestax.mjs canon <command>`, where `node`
  is the Node those variables name (Node 24 on Linux). Never `npx`.
- Without Erlang/Elixir, the only check that runs is
  `node node_modules/lawspec/bin/lawspec.mjs check --config <manifest>`.
- The generated tests pass the format check as emitted. If the check fails on
  a generated file, regenerate; do not format build output by hand.
- `lawspec fmt --check` is not a gate.
- Report each gate as passed, failed or not run. Never infer a pass. Results
  are sampled or finite evidence: give case counts and the domain, and do not
  write "proven".
- No Python formatter is configured.

## Stop and ask before you

- loosen a tolerance, narrow a law (domain, cases, example rows, generation
  budget), or skip or delete a test or mutation;
- add a fallback between capture methods or lowerings, or guess where the
  profile refuses. Unsupported dtypes, devices, layouts, operators and
  mutations raise a named diagnostic with the operation ID;
- change the JSON graph format, the registry schema, or anything exported from
  `lib/tensorloom.ex` or `python/tensorloom/__init__.py`;
- widen the profile (dtype, device, layout) or add a dependency;
- change a pinned version (`.tool-versions`, `.python-version`, `package.json`,
  `pyproject.toml`, `mix.exs`, lockfiles);
- add or change a decision, or touch `canonical_vetting/`. Vetting is a human
  sign-off; never set a verdict;
- replace or bypass the PyTorch reference, or move a comparison out of a law;
- act on a task that reads two ways, or that touches a Known Hazard.

Anything on this list that the assigned issue does not name still needs asking.

## Conventions

- Fallible Elixir public functions (`validate`, `infer`, `expand`, `collapse`,
  `resolve`, `encode`, `decode`, `compile`) return `{:ok, value}` or
  `{:error, [%{op:, code:, message:}]}`, and validate their input and output.
  The builders (`tensor`, `op`, `graph` and the like) return plain maps.
  Python raises `Diagnostic(code, message, op)`.
- Documents under `docs/` start with `id`, `kind`, `title` frontmatter and cite
  only references that exist in `canonical_refs.yaml` or
  `canonical_decisions.yaml`.
- When a change adds to something a document lists or counts (operations,
  modules, law families, case counts), update that document in the same
  change. Propose edits for anything else your change makes stale.
- One issue per branch, cut from `main`. The PR description names the issue.
  Merges are squash-and-merge.
- Not in force until TL-60: `@spec` on every public function, and dialyzer. You
  may spec a function you add. Do not retrofit, and do not add the tooling.

## Known hazards

Flag these. Do not silently fix, copy or work around them.

- `concatenate_shape/2`, `reduce_shape/1` and `matmul_shape/2` in
  `law_adapters.ex` fix the axis or the rank their laws' titles range over, so
  "concatenation adds only its selected dimension", "reduction removes exactly
  its selected dimension" and "matmul derives outer dimensions" each check one
  axis, or rank 2 alone. TL-05 widened the six adapters its issue named and
  left these three, which its Done condition reads as also in scope. Do not
  copy the pattern.
- The conformance suite is incomplete: about a quarter of the registry's
  operations appear in no executed case. A green suite does not show those
  operations are correct (TL-29).
- Canon review is pending for every record, so a clean `npm run verify` exits 2.
- The pinned Canon CLI segfaults on both `canon vet` and `canon check` under
  Node 22.23.5 on Linux, on untouched `main`, in a container and on GitHub's
  runners. It runs under Node 24.22.3 on the runners, so CI runs Canon there.
  See Gates for what to do.
- The pinned LawSpec 0.31.0 CLI segfaults under Node 22.23.5 on Linux, in
  `check`, `generate` and `test`, intermittently and depending on the law
  files and on `.lawspec/cache`. V8 runs a full garbage collection inside one
  of LawSpec's WASI calls and crashes walking the stack. It ran without a
  crash under Node 24.22.3, so the gates run LawSpec there (TL-71). Symptom:
  verify ends `definitions-failed`, `generation-failed` or `tests-failed`
  with `signal SIGSEGV`, or `npm run setup` fails in `lawspec generate`. If
  verify printed `LawSpec runs under Node v22`, set `TENSORLOOM_LAWSPEC_NODE`
  as in Gates and run again. A SIGSEGV under Node 24 is new: stop and report
  it with the command and the law files.
- One committed `.lawspec` file fails `lawspec fmt --check`. Do not reformat law
  files you are not changing.
