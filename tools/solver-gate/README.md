# Solver CI acceptance gate

## Context

Riverline compares different solvers and optimizations on frozen games. A successful
build alone does not show that a proposed change kept the tests, fixtures, weights,
and independent checks that make those comparisons useful.

## Problem

If a pull request can replace both the solver and the acceptance rules used to judge
it, a green check is weak evidence.

## Decision

[Solver correctness](../../.github/workflows/solver-correctness.yml) runs on
`pull_request` and checks out two revisions:

| Checkout | What it contributes |
| --- | --- |
| **Base commit** (`guard-base`) | Reviewed gate program, fixture hashes and named test witnesses, and the gate's own unit tests. A missing, incomplete, or invalid guard fails the normal job. |
| **Proposed commit** (`candidate`) | Solver sources, tests, fixtures, and benchmark inputs to be checked against the base rules. Candidate changes to the gate do not select the normal run's rules. |

This Rust job skips changes confined to Markdown. The base guard is mandatory.
Changes to guard code or fixtures need review before they can govern later PRs.

The job uses read-only repository contents permissions, no passed secrets, no
persisted Git credentials, a checkout Action pinned by commit, and Rust 1.85.1.
This is a test-integrity measure, not a sandbox for arbitrary candidate code. A PR can
still propose changes to the workflow definition itself; review workflow and gate
changes explicitly. Check the actual run and selected guard, not just the label
`solver-correctness`. Adding or observing the workflow does not configure branch
protection or make it required.

## Evidence

The workflow exercises the gate unit tests; checks frozen fixture hashes; runs the
named Rust witnesses, locked test suites, benchmark verification, and figure check;
then independently replays a public weighted turn result and checks that a corrupted
snapshot is rejected. Open the [workflow runs](https://github.com/tyRant-yun/AskSolver-Core/actions/workflows/solver-correctness.yml)
for the checkout SHAs, selected path, and output. Observe a real run before deciding
whether to require its check.

A cloud pass establishes correctness evidence on the covered fixtures. It does
**not** establish wide-solve speed, Windows physical-memory limits, installer
behavior, or release readiness. The separate Windows receipt validator checks the
internal consistency of supplied matched evidence; it does not collect or
authenticate that evidence. See the [benchmark protocol](../../benchmarks/HEAD-TO-HEAD.md)
and [research acceptance notes](../../docs/research/acceptance.md) for the wider
claims and their evidence requirements.
