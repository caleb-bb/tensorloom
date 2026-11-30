<!--
Maintainer notes (HTML comments are stripped before injection).
Drafted and self-reviewed 2026-11-30. Policy choices reviewed by the
maintainer the same day.
Gates executed 2026-11-30 in a cloud session (Erlang/OTP 29.1, Elixir 1.20.4,
Node 22.23.5): setup, format check, compile, verify, mix test and demo.
Both LawSpec components passed, mix test passed 211, the demo passed, and
verify exited 1 because the Canon CLI segfaulted.
-->

# CLAUDE.md — Operational Contract for Tensorloom

Rules for every task. `README.md` covers setup and the API; `graph_notation.txt`
covers semantics. Read both first.

`TL-nn` names an item in `docs/explanation/nx-import-issues.md` and is GitHub
issue `#nn`. The issue is the current text; the document is the plan as filed.
Read only the issue you are working on and its dependencies.

## Authority

- `canonical_decisions.yaml` is normative (`ref:DEC-…`).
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
- `priv/operations.json` is the only list of operations. Both runtimes read it.
- Build output, git-ignored — never edit or commit: `generated/`,
  `test/support/`, `test/*_lawspec_test.exs`, `python/lawspec_generated/`,
  `python/lawspec_tests/`, `artifacts/`, `.lawspec/`.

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
npm run verify                 # regenerates, runs both LawSpec components, then Canon; about 6 minutes
mix test                       # adds the authored ExUnit tests
```

- The generated tests pass the format check as emitted. If the check fails on
  a generated file, regenerate; do not format build output by hand.
- `npm run verify` exits **0** (all passed), **2** (tests passed, Canon review
  pending — the expected state) or **1** (a definition or test failed, or the
  Canon CLI crashed). On 1, read the console: a
  `<component>: LawSpec native execution passed` line for both components
  means the failure is Canon's.
- `npm run verify -- --cached` is for iterating. Report a fresh run.
- Invoke LawSpec and Canon through the npm scripts or
  `node node_modules/<tool>/bin/<tool>.mjs`. Never `npx`.
- Without Erlang/Elixir, the only check that runs is
  `node node_modules/lawspec/bin/lawspec.mjs check --config <manifest>`.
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

An assigned backlog item pre-approves the changes its scope names. Anything on
this list that the item does not name still needs asking.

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
  return verdicts over one fixed graph, against the adapter rule (TL-05).
- Canon review is pending for every record, so a clean `npm run verify` exits 2.
- The pinned Canon CLI segfaults on `canon check` and `canon vet` under
  Node 22.23.5 in a Linux container, on untouched `main` and with the full
  toolchain installed. There `npm run verify` exits 1 after both LawSpec
  components pass.
- One committed `.lawspec` file fails `lawspec fmt --check`. Do not reformat law
  files you are not changing.
- No CI yet (TL-01). The local gates are the only gates.
