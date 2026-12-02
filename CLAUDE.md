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
| Laws | `laws/*.lawspec` | `python/laws/conformance.lawspec` |
| Adapters | `lib/tensorloom/law_adapters.ex` | `python/tensorloom/law_native.py`; types in `law_domain.py`; generators in `law_generators.py` |
| Other authored tests | `test/core_test.exs` | none — do not add pytest files |

- Each function and data type a law declares is bound to authored code under
  `:native-bindings` in its manifest. A new one needs a binding there.
- `lawspec.edn` lists its law files by name under `:sources`. A new Elixir law
  file is not checked until it is added there. The Python manifest takes the
  whole `laws` directory.
- `priv/operations.json` is the only list of operations. Both runtimes read it.
- Build output, git-ignored — never edit or commit, and never put authored
  code there: `generated/`, `test/support/`, `test/*_lawspec_test.exs`,
  `python/lawspec_generated/`, `python/lawspec_tests/`, `artifacts/`,
  `.lawspec/`.

## Order of work

*Provisional until TL-04 merges. That change replaces this section with a
pointer to its contributor document.*

For any behaviour change:

1. Write or extend the law and its bounded domain. Stop for review of the law
   diff unless told to proceed.
2. `npm run generate`.
3. Write the adapter: build inputs, call the public API, return observations.
   No assertions, no boolean verdicts, no fixture narrower than the law's title.
4. Implement.
5. For a new law, add a mutation it must reject.
6. Run the gates. Iterate on the implementation, not the law.

A new operation is one registry entry, its shape rule, a kernel per lowering
and a law. A change to the registry schema or the JSON graph format lands in
both runtimes together.

Copy LawSpec syntax and `prelude.` names from an existing `.lawspec` file, never
from memory.

## Red suite

1. The law is right per the decisions and notation → fix the implementation.
2. The user changed the contract → change the law first, then the code. Say so
   in the PR.
3. Otherwise → stop and ask. Loosening anything to reach green is this case.

## Gates

*Provisional until TL-01 merges. That change replaces this section with the CI
workflow's exact steps. Until then these commands, executed by hand on
2026-11-30, are the gates.*

Fresh checkout (Node ≥ 22, uv, and the versions in `.tool-versions`):
`npm ci`, `mix local.hex --force`, `npm run setup`. The maintainer's
"Tensorloom" cloud environment has a setup script that does this; it is not in
the repository yet (TL-59).

Before every push:

```bash
mix format --check-formatted
mix compile                    # Python calls the dev build with --no-compile; without this it tests stale Elixir
rm -rf .lawspec/cache python/.lawspec/cache  # LawSpec check can segfault on a cached run; see Known hazards
npm run verify                 # regenerates, runs both LawSpec components, then Canon; about 6 minutes
mix test                       # adds the authored ExUnit tests
```

- `npm run verify` exits **0** (all passed), **2** (tests passed, Canon review
  pending) or **1** (a definition or test failed, or Canon did not run
  cleanly).
- **Where Canon crashes**, verify prints
  `<component>: LawSpec native execution passed` for both components and then
  exits 1. That counts as: LawSpec passed, Canon not run. You may push. Say so
  in the PR. A change to `docs/`, `canonical_decisions.yaml` or
  `canonical_refs.yaml` is then unchecked by Canon; say that too.
- Any other exit 1 is a failure. Use the Red suite rules.
- Case counts are in `artifacts/elixir-native.stderr.log` (ExUnit's
  `Result: N passed`) and `artifacts/pytorch-native.stderr.log` (one pytest
  `N passed in …` line per run; add them). `artifacts/*-native.json` lists
  the laws that ran (`ran`) and whether all passed (`ok`), not case counts.
  `artifacts/verification-summary.json` is not written when Canon crashes.
- `npm run verify -- --cached` is for iterating. Report a fresh run.
- Invoke the tools through the npm scripts, or as
  `node node_modules/lawspec/bin/lawspec.mjs` and
  `node node_modules/ricestax/bin/ricestax.mjs canon <command>`. Never `npx`.
- Without Erlang/Elixir, the only check that runs is
  `node node_modules/lawspec/bin/lawspec.mjs check --config <manifest>`.
- The generated tests pass the format check as emitted. If the check fails on
  a generated file, regenerate; do not format build output by hand.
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

- `codec/1`, `rewrites/1` and `resolve_independent/2` in `law_adapters.ex`
  return verdicts over fixed graphs, against the adapter rule. `permutation/1`,
  `reshape_shape/1` and `slice_shape/2` use fixtures narrower than their laws'
  titles. Do not copy either pattern (TL-05).
- The conformance suite is incomplete: about a quarter of the registry's
  operations appear in no executed case. A green suite does not show those
  operations are correct (TL-29).
- Canon review is pending for every record, so a clean `npm run verify` exits 2.
- The pinned Canon CLI segfaults on `canon vet` under Node 22.23.5 in a Linux
  container, on untouched `main`. See Gates for what to do.
- The pinned LawSpec 0.31.0 CLI can segfault in `lawspec check` when it reads
  its own cache: `.lawspec/cache` for `lawspec.edn`, `python/.lawspec/cache`
  for `python/lawspec.edn`. Whether it does depends on the law files' content;
  a same-length comment change can trigger it, and an edit can move it from one
  component to the other. A run with no cache passes. Symptom: verify prints
  `elixir-definitions` or `pytorch-definitions`, then exits 1 with no further
  output. Clear both caches before verify, as in Gates, and say so in the PR
  (TL-52).
- One committed `.lawspec` file fails `lawspec fmt --check`. Do not reformat law
  files you are not changing.
