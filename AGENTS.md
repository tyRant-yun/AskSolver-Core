# Riverline Solver

Read the [project overview](README.md), [engineering guide](docs/README.md) and [contribution notes](CONTRIBUTING.md) first. Follow the user's language. Keep operator-local notes, machine paths and raw data out of the public tree.

1. Check the repository root, branch, HEAD, worktrees and existing edits before writing. Keep concurrent tasks in disjoint paths. Use fresh output directories under `target/`.
2. Keep game rules in the IR and engine modules. Use 100 cbb per bb. Preserve physical hand weights, card removal, legal action order, rounding, all-ins and limits. Aggregate compatible opponent hands before choosing a best response.
3. Use versioned launch settings for new runs. Keep historical evidence and independent checks frozen. Do not derive acceptance values from candidate outputs. Explain changes to CLI, archive, build identity or policy semantics.
4. Validate the affected paths using [the test guide](CONTRIBUTING.md). Test the root and CPU crates independently. For worker changes test both the host and reader. Run one GPU timing job at a time and record hardware, workload and query boundary. Never hide refusal, fallback, changed precision or capped attempts.
5. Keep both homepages aligned. Update the experiment catalog and linked evidence when publishing results. Report tests run, untested cases and limitations. Never distribute private ranges, strategy archives, device IDs or local coordination files.
