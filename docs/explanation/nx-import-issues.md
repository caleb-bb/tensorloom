---
id: tensorloom.nx-import-issues
kind: explanation
title: Overview of the backlog for importing published models into Elixir and Nx
---
# Backlog overview: arXiv ID to a running Nx model

**Goal.** Given an arXiv ID, produce an Nx model in Elixir that runs the paper's
published PyTorch weights, with evidence that it computes what PyTorch computes.

**In scope.** The forward pass of models `torch.export` can capture, for
inference and fine-tuning.

**Out of scope.** Reproducing a training run. Code that will not export (custom
autograd functions, hooks, native extensions). Papers with no published code
and weights.

## Where the work is

The backlog is tracked as GitHub issues, and the issues are the only current
text. Backlog item `TL-NN` is issue `#NN`. Issue #56 is the index and carries
the dependency waves. TL-56 was merged into TL-39 before filing.

The conventions the issues rely on, and the decisions already made, are in
`CLAUDE.md` under "Backlog".

## Milestones

| Milestone label | Issues | What it delivers |
| --- | --- | --- |
| `M0` Groundwork | #1 to #5, #59 | CI, the agent contract, sound graph laws |
| `MN` Numerical agreement | #52 to #55, #57, #58 | A checked tolerance policy and local verification |
| `M1` Nx backend | #6 to #20, #29 | The existing operations running on Nx |
| `M2` Scale | #21 to #26, #61 | External weights, a wider profile, a usable library |
| `M3` Capture breadth | #27, #28, #30 to #38 | Core-ATen capture and the operations it needs |
| `M4` Real models | #39 to #44, #64 | Published models, including Qwen3-0.6B, agreeing with PyTorch |
| `MA` Axon target | #62, #63 | An Axon model as a second output |
| `M5` arXiv front door | #45 to #51 | The import command |
| `deferred` | #60 | Typespecs and dialyzer |

## How M1 is judged

The existing conformance suite does not execute every operation, and its
families mix values with gradients. So:

- Each kernel issue brings an executed per-operation law for its own
  operations, from the template in #29.
- The Nx column of the conformance law (#17) starts empty. Each issue adds the
  families it makes pass. Values come first; gradients join in #20.
- #20 closes the milestone: every family that applies to Nx passes, values and
  gradients.
