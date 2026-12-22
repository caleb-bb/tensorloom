---
id: tensorloom.how-to.law-first-contribution
kind: how-to
title: Change Tensorloom behaviour law first
---
# Change Tensorloom behaviour law first

Every behaviour change in Tensorloom starts from a LawSpec law. The law states
the contract over a bounded domain. An adapter only gathers what the
implementation does. The implementation is then made to satisfy the law. A
new law also gets a deliberate defect, a *mutation*, that shows the law can
fail: its law-file part is written with the law, and its defect is injected
after the implementation. LawSpec owns the domain, the comparison and mutation
rejection; adapters contain no conformance assertions
(ref:DEC-law-owned-conformance). Generated code stays local
(ref:DEC-build-artifacts).

This page gives the order of work. `CLAUDE.md` holds the rest of the contract:
the file layout, the gates, what to do when the suite is red, and the list of
changes that need the maintainer first. Where this page and `CLAUDE.md`
disagree, stop and flag it.

## The order

1. Write or extend the law and its bounded domain, and register what it
   declares. For a new law, also write the law-file part of its mutation,
   which step 5 describes.
2. Run `npm run generate`.
3. Write the adapter.
4. Implement.
5. For a new law, inject its mutation and check that the law rejects it.
6. Run the gates. Iterate on the implementation, not the law.

Stop after step 1 for review of the law diff, unless you were told to proceed.
That diff includes the mutation's law-file part, so the laws that show the
suite can fail are reviewed with the law they test.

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

For a new law, write the law-file part of its mutation now: the defect
constructors and, on the Elixir side, the relation, the witnesses and the two
laws that step 5 describes. Register its types, constructors and declarations
in the same step, as the next section says.

Copy LawSpec syntax and `prelude.` names from an existing `.lawspec` file,
never from memory.

### Register what the law declares

Each function and data type the law declares is bound to authored code under
`:native-bindings` in its manifest:

| Side | Manifest | Bindings point into |
| --- | --- | --- |
| Elixir frontend | `lawspec.edn` | `lib/tensorloom/law_adapters.ex` |
| Python backend | `python/lawspec.edn` | `python/tensorloom/law_native.py`, types in `law_domain.py`, generators in `law_generators.py` |

A new declaration or type needs a binding there, added in this step. Without
one, `npm run generate` refuses a new Elixir declaration, and `lawspec check`
refuses a new Python constructor. A binding to native code that is not written
yet is accepted, so define only the empty structs or classes that new
constructors name now; native functions can wait for step 3.

The manifests find law files differently. `lawspec.edn` lists its law files by
name under `:sources`, so a new Elixir law file must be added there or it is
not checked. `python/lawspec.edn` takes the whole `laws` directory, so a new
file under `python/laws/` is picked up as it is. It also lists
`../laws/tolerance.lawspec`, the tolerance unit both components compile; a new
file shared by both components must be added to both manifests.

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
  not enough on its own: `concatenate_shape/2` uses the matrix it is given but
  always concatenates along axis 1, so its law, "concatenation adds only its
  selected dimension", only ever checks that one axis.

TL-05 removed the six adapters that broke these rules, by taking the choice
each of them had fixed from the law instead: `codec/1`, `rewrites/1` and
`resolve_independent/2` now return observations over a generated graph
description, and `permutation/2`, `reshape_shape/2` and `slice_shape/4` take
the arrangement, the target shape and the axis from their laws. `CLAUDE.md`
lists the adapters that still fix an axis or a rank under "Known hazards". Do
not copy them.

## 4. Implement

Change the implementation until the law passes. If the law looks wrong, do not
change it on your own: follow "Red suite" in `CLAUDE.md`.

## 5. Inject a mutation the law must reject

A passing law is weak evidence on its own: a law that cannot fail also passes. A
mutation is a named, deliberate defect in the code path the law exercises. The
law's own comparison must reject it on a stated input, its *witness*. That shows
the law can tell the defect from correct behaviour.

A mutation has a law-file part and a native part. The law-file part is written
in step 1, with its bindings and the empty structs or classes its constructors
name, so it is reviewed with the law and `npm run generate` accepts it. The
native part comes after the implementation: the mutant code, the injection
and, on the Python side, the witness.

These rules hold on both sides:

- The defect is rejected by the comparison of the law it targets, not by a new
  or weaker check written for the mutation. So the targeted law states its
  relation through a named LawSpec function returning `Bool`, and the mutation
  law calls that same function. In Python, the conformance law and its
  mutation law both call `equivalent`.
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
- The corrupted value stays valid: every later step on the law's code path
  accepts it. A value that validation rejects is caught by validation, not by
  the law; if a defect can only be modelled that way, choose another defect,
  or stop and ask. An adapter that fails on a diagnostic turns a breach into
  an error. One that reports the diagnostic as its result instead, as
  Python's `infer_shape` reports `rejected`, would let the mutation law pass,
  so for such an adapter add a third law over the sum type: the mutant's
  result on the witness is not a diagnostic.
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

The defect is injected in one of three ways:

- **Patch a kernel for the call.** `mutated` defines a wrapper that calls the
  real function and corrupts its arguments or result, and installs it with
  `unittest.mock.patch.object` only while the case runs. `ReverseMask` wraps
  `kernels.execute`; `BiasedVariance` wraps `kernels.batch_expanded`.
- **Rewrite generated source.** `mutated` passes the defect's name to
  `run_case`, which passes it on to the code that builds the witness's module.
  That code edits the generated source before loading it: `compiled()` does so
  for `DuplicateParameter`, and `control_case()` for `ExecuteBothBranches`.
  `mutated` itself never sees the source.
- **Patch capture for the call.** When the defect is in what capture
  records rather than in how a kernel runs, `mutated` wraps a function of
  `tensorloom.capture` with `unittest.mock.patch.object`, as for a kernel,
  and corrupts what it returns. `DropAlpha` wraps `capture.signature`, which
  turns a captured call's keywords into attributes, and deletes `alpha`, so
  the graph records a plain `add` where capture should refuse. Its witness
  is a refusal, which is why the conformance file also states that a mutant
  whose witness is a refusal runs to completion.

`Mutation` and its law target the conformance law only. To add a mutation of
that law: in step 1, with the law, add a constructor to `Mutation`, define it
in `law_domain.py` and bind it in `python/lawspec.edn`. After the
implementation, give it a witness in `mutation_case` and inject it in one of
the three ways above: a kernel or capture patch goes in `mutated`; a source rewrite goes in
the code that builds the witness's module, such as `compiled()` or
`control_case()`. The existing law's title, "deliberate compiler defects
violate observable conformance", predates the titling rule above and is not
changed here.

A mutation of any other Python law gets its own law-file part, as on the
Elixir side below: the law's relation as a named `Bool` function, its own sum
type, a mutant declaration, a witness function and the two laws. Inject its
defect at a seam on that law's code path. A kernel patch or a source rewrite
reaches only laws that run Tensorloom's PyTorch code. The shape law, for
example, gets its result from Elixir through the `elixir()` bridge, so its
seam is that bridge: for the call, patch `elixir` where `law_native.py`
imports it, and corrupt the result it returns. That adapter reports
diagnostics as results, so it also needs the third law above. This has not
been executed yet; if it does not fit, stop and ask.

### Elixir: the pattern to use

This pattern has been executed: TL-75 uses it for the attribute law in
`laws/attributes.lawspec`, and TL-05 for the codec and rewrite laws in
`laws/graphs.lawspec`. Follow it, and if a new mutation does not fit, stop and
ask rather than work around it.

The BEAM has no equivalent of `patch.object` without a new dependency, and
adding one needs approval. So the defect is injected in the adapter, at the
public API boundary. Do this once for each targeted law.

In the targeted law's file and `lawspec.edn`, as part of step 1 (keeping the
law-file part in the targeted law's file means `:sources` does not change):

- **Name the relation.** Write the targeted law's comparison as a LawSpec
  function returning `Bool`, from the law's input and the adapter's result.
  State the targeted law as that function, applied to the input and to the
  adapter's result on it, which `must be true`. This is how the conformance
  law in `python/laws/conformance.lawspec` uses `equivalent`; copy the form
  from there.
- **Declare the domain.** Declare a sum type with one constructor per defect,
  named for the law it targets, and a mutant function that takes a defect and
  the targeted law's input and returns the adapter's result type. Write the
  witness as a LawSpec function from the sum type to the targeted law's
  input, so each witness exists once and LawSpec owns it.
- **State two laws over the sum type**, both calling the relation on the
  witness. The first applies it to the witness and the adapter's result on
  the witness, and that `must be true`: the witness passes without the
  defect. The second applies it to the witness and the mutant's result on the
  same witness, and that `must be false`: the law rejects the defect. The
  conformance law and its mutation law state `equivalent` the same two ways.
- **Bind** the type, each constructor and the mutant function under
  `:native-bindings` in `lawspec.edn`, in this step: without the binding for
  the mutant function, `npm run generate` refuses it. The relation and the
  witness function are LawSpec code and need no binding. The constructors are
  unit constructors (`:style "unit"`), each an empty struct; define the
  structs now, in `lib/tensorloom/law_adapters.ex` beside
  `Tensorloom.MatrixShape`. The pinned LawSpec package's own example,
  `node_modules/lawspec/examples/native-payments/elixir`, binds unit
  constructors this way (ref:lawspec-native-bindings).

In `lib/tensorloom/law_adapters.ex`, with the adapter:

- **Share the pipeline.** Put the targeted adapter's sequence of public API
  calls in one private function, with one function argument for each call a
  defect may replace. Each call site gets its own argument, even when two of
  them call the same public function, so a defect replaces one call and not
  every call to that function. The bound adapter passes the real functions.
  The mutant passes them with exactly one replaced by a private wrapper,
  which calls the real function and corrupts its argument or result. A later
  change to the adapter's pipeline then reaches the mutant too.
- **Keep the corrupted value valid**, as the rules above require. The
  fallible public functions validate their input. If the pipeline unwraps
  `{:ok, value}`, a value the next call rejects ends the mutant in an error,
  which is not a rejection by the law. If it returns diagnostics as its
  result instead, add the third law that the rules above describe.

TL-05's two mutations are the worked example. They target two different laws,
so they have two sum types, `CodecDefect` and `RewriteDefect`, each with its
own relation, witness function, mutant function and pair of laws. The codec
pipeline takes the decode call as an argument: the adapter passes
`Tensorloom.decode/1`, and the "codec that drops metadata" mutant passes a
wrapper that calls it and deletes the metadata from the decoded graph. In the
rewrite pipeline, expanding the collapsed graph and expanding it again to
check stability are separate arguments, and the "expand that renames a shared
state reference" mutant replaces only the first. Its wrapper points one use of
a shared parameter at a new parameter holding a copy of its data. The graph
stays valid, but two parameters now exist where the notation allows one
(ref:DEC-state).

That graph still infers the same result type and is still stable under a
second expansion, so a relation that checks only those two things does not
reject the mutation, as TL-05's own run confirmed. The rewrite law's relation
compares state identity as well, which ref:DEC-rewrites already requires.
A witness must also lie in its law's domain, so TL-05's graph description
names more than the ops, arity, tuples and regions its issue listed: a shared
parameter with an alias of it, for the rewrite witness, and metadata, for the
codec witness.

Do not inject the defect any other way:

- No hook in implementation modules, such as a check of the application
  environment or the process dictionary. Production code carries no test
  switches.
- No global state that outlives the call.
- No new dependency, such as a mocking library, without approval.

The limit of this pattern: it can corrupt only what crosses a public API call.
A defect inside a single call, such as a wrong step in the middle of `expand`,
is modelled by corrupting that call's result in the same way.

### Laws with no native code

Some laws call no adapter: every function they check is LawSpec code, such as
the comparator in `laws/tolerance.lawspec` (ref:DEC-tolerance-policy). There is
no seam to patch and nothing to bind, so the defect is written in LawSpec, next
to the law, in step 1. TL-52 introduced this pattern:

- **Declare the defects** as one sum type, `ComparatorDefect` in TL-52. This
  is the one departure from the rules above: the laws of one unit can share a
  sum type when they check the same functions, because one defect can break
  several of them. Each law must still be broken by at least one defect.
- **Write each defect as a defective copy of a function**, such as
  `defectiveTable` or `defectiveWithin`. Build it from the real functions, so
  that whatever the defect does not touch behaves exactly as before. The real
  functions carry no switch.
- **Select with a `Maybe`.** Selector functions such as `closeUnder` take a
  `Maybe ComparatorDefect`: `Absent` calls the real function, `closeSample`,
  and `Present` calls the defective copy. Only the mutation laws call the
  selectors.
- **Write the witnesses once**, as one function from that `Maybe` to `Bool`,
  `witnessesHold`: the conjunction of each targeted law's relation at one
  witness in its domain, evaluated through the selectors.
- **State two laws.** `witnessesHold Absent must be true`, so every witness
  passes without a defect. Then, over the defect type, a named helper,
  `defectBreaksAWitness defect`, defined as
  `not (witnessesHold (Present defect))`, that `must be true`.

Do not write the second law as `witnessesHold (Present defect) must be false`.
LawSpec reads a quantified requirement on a constructor pattern as a partial
specification of `witnessesHold` and refutes it with "not covered:
variant = Absent". The helper is applied to the bare quantified variable, which
covers its whole domain.

The definition check evaluates both laws over the finite defect type, so a
defect that breaks no witness fails `lawspec check`. It does not show that each
defect breaks the witness meant for it. Check that once, for example with a
scratch law comparing each variant's list of witness results with the list you
expect, and do not commit the scratch law.

## 6. Run the gates

Run the gates exactly as `CLAUDE.md` lists them, and report each as passed,
failed or not run. While iterating, `npm run verify -- --cached` reuses current
evidence; report a fresh run. If the suite is red, fix the implementation, not
the law, and follow "Red suite" in `CLAUDE.md`.
