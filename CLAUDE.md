<!--
CLAUDE.md — Operational Contract for Tensorloom
Maintainer metadata:
  drafted 2026-11-30 from a read of the repository; not yet reviewed by a human.
  The gate commands below come from README.md and scripts/*.mjs. They were not
  executed when this file was drafted: the drafting session had no Elixir
  toolchain, and the pinned Canon CLI crashed there (see Known Defects).
  Backlog IDs (TL-nn) refer to docs/explanation/nx-import-issues.md. They are
  not GitHub issue numbers. When an item is cut as a GitHub issue, replace the
  TL-nn reference here with the issue link.
-->

# CLAUDE.md — Operational Contract for Tensorloom

This file governs how you work on Tensorloom. The README says what the project
is; `graph_notation.txt` says what a graph means. This file says what you must
do. Read all three before making changes.

It holds only rules that apply to every task. Task-specific detail belongs in
path-scoped files under `.claude/rules/`, which do not exist yet.

---

## Authority

When sources disagree, the higher one wins and you flag the disagreement.
Do not silently follow the lower one.

1. `canonical_decisions.yaml` — recorded decisions, cited as `ref:DEC-…`.
2. `graph_notation.txt` — the normative semantics.
3. The `.lawspec` contracts in `laws/` and `python/laws/`.
4. The code.

This file governs process, not semantics. If it contradicts what the code or
scripts do, this file wins; flag the discrepancy. If two normative sources
contradict each other, stop and ask.

---

## Context Loading

### Always load before any task
- `README.md` — setup, commands, public API.
- `graph_notation.txt` — values, state, control flow, rewrites.

### Load by trigger

| When you are about to... | Load |
|---|---|
| Add or change an operation | `priv/operations.json` (the entry and one similar entry); `docs/reference/pytorch-comparison.md`; the kernel in `python/tensorloom/kernels.py`; the shape rule in `lib/tensorloom/shape.ex` and `inference.ex` |
| Change a module that a law covers (`lib/`, `python/tensorloom/`, `priv/operations.json`) | The covering `.lawspec` file; its manifest (`lawspec.edn` or `python/lawspec.edn`); `docs/reference/law-owned-conformance.md` |
| Write or change a law or an adapter | An existing law of the same kind; `lib/tensorloom/law_adapters.ex` or `python/tensorloom/law_native.py`; the "Adapters" rules below |
| Touch capture | `python/tensorloom/capture.py`; the `imports` field of the registry entries involved; `ref:DEC-import` |
| Touch expand, collapse or resolve | `lib/tensorloom/rewrite.ex` and `library.ex`; the "Rewrites" section of the notation |
| Change the JSON graph format or the registry schema | Stop and ask first (see below). Then both runtimes' readers. |
| Add or change a document under `docs/` | An existing document's frontmatter; `canon.yaml`; `canonical_refs.yaml` for any `ref:` you cite |
| Work on the Nx backend or model import | `docs/explanation/nx-import-issues.md`, the issue you are implementing and its dependencies |

---

## Order of Work

> **Provisional.** Drafted ahead of backlog item TL-04, which will define this
> rule in a contributor document. **Ends when TL-04 merges:** replace this
> section with a pointer to that document and delete this notice. Until then,
> this section is binding as written.

Laws are the contract; code satisfies it. For any behaviour change:

1. **Spec.** The user describes the change.
2. **Law first.** Write or extend the `.lawspec` contract and its bounded
   domain before touching the implementation. If the change is non-trivial,
   push the law diff for review and stop for approval.
3. **Generate.** `npm run generate` produces the tests and adapter stubs.
4. **Adapter.** It exposes the code and returns observations. Nothing more.
5. **Implement** against the reviewed law.
6. **Mutation.** Add a deliberately wrong variant that the law must reject.
7. **Run the gates.** Iterate on the implementation, not the law, until green.

A law written after the implementation encodes what the code did, not what it
should do.

### Adapters

- No assertions and no boolean verdicts. The law owns the comparison.
- No fixed fixture that makes the law's domain smaller than its title claims.
- An adapter may build inputs, call the public API and return what it saw.

Some existing adapters break these rules (see Known Defects). Do not copy them.

---

## When the Suite Is Red

Classify before reacting:

1. The law asserts behaviour the notation says is **correct** → fix the
   implementation. Do not edit the law.
2. The law asserts behaviour the user says **should change** → change the law
   first, then the implementation. State the contract change in the PR.
3. **Neither** → stop and ask.

If you are loosening something to get to green, you are almost certainly in
case 3.

---

## Never Without Explicit Approval

- Loosen a tolerance, add a tolerance row, or change which side is the
  reference in a comparison.
- Narrow a law: remove a case from its domain, widen an input exclusion, lower
  a generation budget, or drop an example row.
- Put an assertion or verdict in an adapter.
- Skip, tag out or delete a test or a mutation.
- Edit a generated file. `generated/`, `test/support/`, `test/*_lawspec_test.exs`,
  `python/lawspec_generated/` and `python/lawspec_tests/` are git-ignored
  build output. Change the `.lawspec` source or the adapter and regenerate.
- Add a silent fallback: between capture methods, between lowerings, or from a
  failing path to an approximate one.
- Guess where the profile says to refuse. Unsupported dtypes, devices, layouts,
  operators and mutations raise a named diagnostic with the operation ID. Do
  not densify, promote, truncate or drop.
- Write any verdict other than `pending` under `canonical_vetting/`, or
  hand-edit a digest there. Vetting is a human sign-off.
- Change a pinned version in `.tool-versions`, `.python-version`,
  `package.json`, `pyproject.toml`, `mix.exs` or a lockfile.

---

## Quality Gates

> **Provisional.** Drafted ahead of backlog item TL-01, which adds CI. These
> commands were read from the README and scripts and were not run when this
> file was drafted. **Ends when TL-01 merges:** replace the command list with
> the exact steps the CI workflow runs, name the workflow file as the source of
> truth, and delete this notice. If a command here fails for a reason unrelated
> to your change, report it; do not work around it.

Run before every push, from the repository root:

```bash
npm run verify
```

```bash
mix test
```

```bash
mix format --check-formatted
```

- `npm run setup` must have run once in the checkout. Python calls the compiled
  Elixir validator and Elixir calls `.venv/bin/python`, so neither half works
  alone.
- `mix test` needs the generated tests. Run `npm run generate` after changing
  any `.lawspec` file or manifest.
- `npm run verify` exit codes: **0** everything passed; **1** a definition or
  test failed; **2** executable checks passed and Canon is nonpassing. Exit 2
  is the expected state while human review is pending. It is not yours to fix
  (see the vetting rule above). Read `artifacts/verification-summary.json` to
  confirm the executable checks passed.
- Use `npm run verify -- --cached` only while iterating. The run you report
  must be a fresh one.
- Run LawSpec and Canon through the npm scripts. Never `npx`, which can resolve
  a different version from the pinned one.
- No Python formatter or linter is configured. Match the surrounding style.

Report results as they are. Say which commands you ran and which you could not.

---

## Evidence, Not Proof

Tests here are sampled or finitely exhaustive evidence. When you report a
result, say which: how many cases, over what domain, on which engine. Do not
write "verified" or "proven" for a passing property test. The PyTorch reference
and the adapters are trust boundaries; name them when they matter.

---

## Two Runtimes, One Registry

- `priv/operations.json` is the single source for operation names, arity,
  effects, lowerings and capture mappings. Do not hard-code an operation list
  anywhere else.
- A change to the registry schema or the JSON graph format lands in Elixir and
  Python in the same change.
- A new operation is one registry entry, one kernel per backend, one shape
  rule and one law.
- Public Elixir functions return `{:ok, value}` or `{:error, diagnostics}`,
  each diagnostic carrying an operation ID and a code. Keep that shape.

---

## LawSpec Source

Never write a `prelude.` name, or any LawSpec syntax, from memory. Copy the
form from an existing `.lawspec` file in this repository, or from the LawSpec
documentation at the pinned tag (v0.31.0). `npm run verify` checks definitions
first; run it before building on a new definition.

---

## When to Stop and Ask

- **Ambiguous scope** — the task reads more than one way and the readings touch
  different modules.
- **Format or schema change** — the JSON graph format, the registry schema, or
  a LawSpec manifest's bindings.
- **Public API change** — anything exported from `lib/tensorloom.ex` or
  `python/tensorloom/__init__.py`.
- **Decision records** — adding, changing or superseding an entry in
  `canonical_decisions.yaml`. Propose the text; do not write it unasked.
- **Trust boundary** — replacing or bypassing the PyTorch reference, or moving
  a comparison out of a law.
- **Profile widening** — admitting a new dtype, device or layout.
- **New dependency** in any of the three ecosystems.
- **Known-defect adjacency** — the task touches an item in Known Defects.
- **A provisional section whose end condition has been met** but which is
  still in this file. Flag it; see below.

---

## Branches and Pull Requests

- One issue per branch, cut from the default branch.
- The PR description names the issue it closes.
- Do not open a PR unless asked.

---

## Documentation Protocol

After any change to architecture, public API, the registry, conventions or
tooling:

1. Check `README.md`, `graph_notation.txt`, the files under `docs/` and this
   file for stale statements.
2. Propose the specific edits.
3. Make the approved edits before closing the task.

**Enumeration rule.** Where a document lists things (operations, supported
modules, law families, case counts, imported models), a change that adds one
updates the list in the same change. Case counts in the README and
`docs/reference/validation.md` are quoted numbers; re-run and re-quote them.

Documents under `docs/` carry frontmatter (`id`, `kind`, `title`) and cite
decisions as `ref:DEC-…`. Only cite a reference that exists in
`canonical_refs.yaml` or `canonical_decisions.yaml`.

---

## Deferred Rules

These are deliberately **not** in force. Do not apply them early, and do not
add the tooling as a side effect of other work.

- **Typespecs on every public function.** `lib/` has no `@spec` today.
- **Dialyzer as a gate.**

Both start with backlog item TL-60, which is triggered when the Nx backend is
written (TL-19 and TL-20 merged). When TL-60 merges, move the rules it defines
out of this section into an always-on section and delete the entries here.

You may write a `@spec` on a function you are adding if it helps. Do not
retrofit specs across existing modules before TL-60.

---

## Provisional Sections

Two sections above are marked **Provisional**, each with an end condition.

- A provisional section is binding until its end condition is met.
- The change that meets the end condition also rewrites the section and removes
  the notice. That edit is part of the issue's scope, not a follow-up.
- If you find a provisional section whose end condition is already met, do not
  follow it blindly and do not rewrite it yourself. Flag it and ask.
- This section is deleted when no provisional notice remains.

Backlog item TL-59 tracks the remaining work on this file: human review, the
`.claude/rules/` files, and a session-start hook that installs the pinned
toolchain.

---

## Known Defects and Deferred Work

If your task touches one of these, flag it. Do not silently fix or ignore it.

- **Verdict-returning adapters.** `codec/1`, `rewrites/1` and
  `resolve_independent/2` in `lib/tensorloom/law_adapters.ex` compute a boolean
  that the law only checks is true, over one fixed graph. Tracked as TL-05.
- **Weights inline in JSON.** Capture writes parameter data as nested lists
  into the graph, and the compiler pastes them into generated Python. Tracked
  as TL-21.
- **Per-call subprocess bridge.** Each validator call from Python starts
  `mix run`; each compile from Elixir starts Python. Tracked as TL-23.
- **README clone URL** names a different repository owner from this checkout's
  remote. Tracked as TL-03.
- **Canon review is pending** for every decision and document. `npm run verify`
  exits 2 for that reason.
- **Canon CLI crash, unconfirmed.** On 2026-11-30 the pinned `ricestax` CLI
  exited with a segmentation fault on `canon check` and `canon vet` under
  Node 22.23.5 in one cloud session. It has not been reproduced elsewhere. If
  you see it, report it and do not treat the Canon step as passed.
- **No CI.** Tracked as TL-01.
