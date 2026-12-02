---
id: tensorloom.how-to.law-first-contribution
kind: how-to
title: Change Tensorloom behaviour law first
---
# Change Tensorloom behaviour law first

Every behaviour change in Tensorloom starts from a LawSpec law. The law states
the contract over a bounded domain. An adapter only gathers what the
implementation does. The implementation is then made to satisfy the law, and a
deliberate defect, a *mutation*, shows that the law can fail. LawSpec owns the
domain, the comparison and mutation rejection; adapters contain no conformance
assertions (ref:DEC-law-owned-conformance). Generated code stays local
(ref:DEC-build-artifacts).

This page gives the order of work. `CLAUDE.md` holds the rest of the contract:
the file layout, the gates, what to do when the suite is red, and the list of
changes that need the maintainer first. Where this page and `CLAUDE.md`
disagree, stop and flag it.

## The order

1. Write or extend the law and its bounded domain.
2. Run `npm run generate`.
3. Write the adapter.
4. Implement.
5. For a new law, add a mutation the law must reject.
6. Run the gates. Iterate on the implementation, not the law.

Stop after step 1 for review of the law diff, unless you were told to proceed.

A new operation is one entry in `priv/operations.json`, its shape rule, a kernel
for each lowering its entry lists under each target, and a law. Every operation
lists the `pytorch` target (ref:DEC-nx-backend). A change to the registry schema or to the JSON
graph format lands in both runtimes in the same change.

## 1. Write the law and its bounded domain

The law is the contract, so its title must claim no more than its definition
checks. A law titled for all graphs must quantify over a domain of graphs, not
over one graph varied by a width.

Bound the domain explicitly:

- a refinement, such as `Extent` in `laws/shapes.lawspec`, which admits whole
  numbers up to 4;
- a finite sum type, such as `Mutation` or `ConformanceCase` in
  `python/laws/conformance.lawspec`;
- a generator, such as the one the Python manifest binds for `ShapeCase` under
  `:generators`.

Keep known answers as example rows or `example` blocks next to the `for all`
definition, as the shape laws do.

Copy LawSpec syntax and `prelude.` names from an existing `.lawspec` file,
never from memory.

### Register what the law declares

Each function and data type the law declares is bound to authored code under
`:native-bindings` in its manifest:

| Side | Manifest | Bindings point into |
| --- | --- | --- |
| Elixir frontend | `lawspec.edn` | `lib/tensorloom/law_adapters.ex` |
| Python backend | `python/lawspec.edn` | `python/tensorloom/law_native.py`, types in `law_domain.py`, generators in `law_generators.py` |

A new declaration or type needs a binding there.

The manifests find law files differently. `lawspec.edn` lists its law files by
name under `:sources`, so a new Elixir law file must be added there or it is
not checked. `python/lawspec.edn` takes the whole `laws` directory, so a new
file under `python/laws/` is picked up as it is.

## 2. Generate

Run `npm run generate`. It writes the generated runtime and tests for both
components. The outputs are listed under "Build output" in `CLAUDE.md`; never
edit them, commit them, or put authored code in them. If a contract changes,
regenerate.

## 3. Write the adapter

An adapter does three things: build the inputs from the law's value, call the
public API, and return what it observed.

- No assertions and no boolean verdicts. The law compares; the adapter reports.
  A Python adapter returns an `Observation` carrying every output, gradient,
  state sample and diagnostic fact. An Elixir adapter returns the value the
  law's model function also computes, such as a shape.
- No fixture narrower than the law's title. Every value the title ranges over
  comes from the law's input; the adapter fixes none of it. Using the input is
  not enough on its own: `reshape_shape/1` uses the matrix it is given but
  always reshapes it to one flat axis, so its law, "reshape preserves exact
  element counts", only ever checks flattening.

Some committed adapters break these rules. `CLAUDE.md` lists them under "Known
hazards", and TL-05 removes them. Do not copy them.

## 4. Implement

Change the implementation until the law passes. If the law looks wrong, do not
change it on your own: follow "Red suite" in `CLAUDE.md`.

## 5. Add a mutation the law must reject

A passing law is weak evidence on its own: a law that cannot fail also passes. A
mutation is a named, deliberate defect in the code path the law exercises. The
law's own comparison must reject it on a stated input, its *witness*. That shows
the law can tell the defect from correct behaviour.

These rules hold on both sides:

- The defect is rejected by the comparison of the law it targets, not by a new
  or weaker check written for the mutation.
- Each targeted law's mutations form a finite, named domain: a sum type with
  one constructor per defect. Mutations that target different laws get
  separate sum types with distinct names, even in the same law file.
- Each mutation has a witness in the targeted law's domain where the defect is
  observable. A codec that drops metadata is invisible on a graph with no
  metadata. Title the mutation law for what it checks: these defects are
  rejected on their witnesses.
- The witness passes the targeted law without the defect, and the run with the
  defect uses that same witness. Otherwise the mutation law can pass without
  showing anything: if the witness already fails, or the two runs use
  different witnesses, the comparison fails with or without the defect.
- The defect exists only for the duration of the mutated call. Default
  behaviour, and every other test, never sees it.
- A mutation is evidence. Removing or weakening one needs the maintainer's
  approval, as `CLAUDE.md` "Stop and ask" says.

### Python: the existing pattern

In `python/laws/conformance.lawspec`, the type `Mutation` lists the defects.
`mutated` and `mutationReference` map each to an `Observation`, and the law
"deliberate compiler defects violate observable conformance" states that
`equivalent`, the same comparison the conformance law uses, is false for every
defect. Both functions and every constructor are bound in `python/lawspec.edn`.

In `python/tensorloom/law_native.py`:

- `mutation_case` picks each defect's witness, a `ConformanceCase`.
- `mutation_reference` runs the witness through the PyTorch reference.
- `mutated` runs the witness through Tensorloom with the defect injected.

`mutated` and `mutation_reference` both take the witness from `mutation_case`,
so the two runs share it. Each witness is a `ConformanceCase`, and the
conformance law checks every `ConformanceCase`, so each witness is also shown
to pass without its defect.

The defect is injected in one of two ways:

- **Patch a kernel for the call.** `mutated` defines a wrapper that calls the
  real function and corrupts its arguments or result, and installs it with
  `unittest.mock.patch.object` only while the case runs. `ReverseMask` wraps
  `kernels.execute`; `BiasedVariance` wraps `kernels.batch_expanded`.
- **Rewrite generated source.** `mutated` passes the defect's name to
  `run_case`, which edits the generated module's source before loading it.
  `DuplicateParameter` and `ExecuteBothBranches` work this way.

To add a Python mutation: add a constructor to `Mutation`, define it in
`law_domain.py`, bind it in `python/lawspec.edn`, give it a witness in
`mutation_case`, and inject it in `mutated` by one of the two ways above.

### Elixir: the pattern to use

The Elixir side has no mutations yet. TL-05 adds the first two. Use this
pattern; it has not been executed yet, so if it does not fit, stop and ask
rather than work around it.

The BEAM has no equivalent of `patch.object` without a new dependency, and
adding one needs approval. So the defect is injected in the adapter, at the
public API boundary. Do this once for each targeted law:

1. **Declare the domain** in the law file of the targeted law, so `:sources`
   does not change. Declare a sum type with one constructor per defect, named
   for the law it targets, and a mutant function that takes a defect and the
   targeted law's input and returns the targeted adapter's result type. Write
   the witness as a LawSpec function in the same file, from the sum type to
   the targeted law's input, so each witness exists once and LawSpec owns it.
2. **Bind** the type, each constructor and the mutant function under
   `:native-bindings` in `lawspec.edn`. The witness function is LawSpec code
   and needs no binding. The constructors are unit constructors
   (`:style "unit"`), each an empty struct defined in
   `lib/tensorloom/law_adapters.ex` beside `Tensorloom.MatrixShape`. The
   pinned LawSpec package's own example,
   `node_modules/lawspec/examples/native-payments/elixir`, binds unit
   constructors this way (ref:lawspec-native-bindings).
3. **Share the pipeline** in `lib/tensorloom/law_adapters.ex`. Put the
   targeted adapter's sequence of public API calls in one private function
   that takes, as arguments, the calls a defect may replace. The bound adapter
   passes the real functions. The mutant passes them with exactly one replaced
   by a private wrapper, which calls the real function and corrupts its
   argument or result. A later change to the adapter's pipeline then reaches
   the mutant too, instead of leaving it testing an old copy.
4. **State the law**: for every defect, on its witness, the targeted
   adapter's result satisfies the targeted law's relation and the mutant's
   result does not. The first half shows that the witness passes without the
   defect; the second, that the law rejects the defect. Write the check as a
   LawSpec function returning `Bool` that takes the witness and both results,
   the way `equivalent` in `python/laws/conformance.lawspec` takes two
   observations, and state that it `must be true`, as the conformance law
   does with `equivalent`. Where the targeted law says `must be`, the check
   compares with `=`. Copy `and`, `not` and `=` from `equivalent` and
   `tensorsAtDiffer` in that file.

For example, TL-05's two mutations target two different laws, so they get two
sum types, such as `CodecMutation` and `RewriteMutation`, each with its own
mutant function and mutation law. The codec adapter runs encode and decode
through one private function that takes the decode step as an argument: the
adapter passes `Tensorloom.decode/1`, and the "codec that drops metadata"
mutant passes a wrapper that calls `Tensorloom.decode/1` and deletes the
metadata from the decoded graph. The "expand that renames a shared state
reference" mutant passes, in place of `Tensorloom.expand/1`, a wrapper that
calls it and renames one reference to a shared state binding in the expanded
graph.

Do not inject the defect any other way:

- No hook in implementation modules, such as a check of the application
  environment or the process dictionary. Production code carries no test
  switches.
- No global state that outlives the call.
- No new dependency, such as a mocking library, without approval.

The limit of this pattern: it can corrupt only what crosses a public API call.
A defect inside a single call, such as a wrong step in the middle of `expand`,
is modelled by corrupting that call's result in the same way.

## 6. Run the gates

Run the gates exactly as `CLAUDE.md` lists them, and report each as passed,
failed or not run. While iterating, `npm run verify -- --cached` reuses current
evidence; report a fresh run. If the suite is red, fix the implementation, not
the law, and follow "Red suite" in `CLAUDE.md`.
