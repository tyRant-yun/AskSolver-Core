# Independent CPU implementation / 自研 CPU 内核

**Question.** How can the solver traverse more of the same weighted heads-up game without changing the declared tree or hiding failure to meet its quality target? This crate is standalone; the historical comparison engine is not a runtime dependency.

## Follow a result from input to archive

The opt-in [compact CPU experiment](COMPACT.md) stops after training and in-memory evaluation. It has its own executable and does not change the archive or the default worker.

| Layer | Entry points | Invariant |
|---|---|---|
| Interpret request | [CLI](independent_cli.rs), [request parser](postflop_args.rs), [native guard](native_memory.rs) | Cap failures reject the unchanged request; they do not prune an action or range. |
| Build public game | [IR](../ir/), [turn policy](turn_policy.rs), [flop arena](flop_policy.rs) | Public history, physical cards and the acting private combination identify a decision. A common shape or rank plan does not make two histories equivalent. |
| Evaluate a fixed policy | [River reference](river_reference.rs), [prepared flop/turn traversal](frozen_flop.rs), [terminal mass](terminal_mass.rs) | Mask both seats on chance edges, sum over compatible hidden hands before maximizing, and return unmatched chips. |
| Improve the policy | [Factored trainer](flop_factored_train.rs), [guarded turn trial](turn_factored_trial.rs) | Freeze the policy for the current update. Counterfactual values carry opponent action reach; average strategy weights use own reach and compatible base mass. |
| Export and validate | [River wire](EXPORT.md), [turn/flop checks](TURN.md), [independent oracle](../../tests/oracle/RIVER-CROSSCHECK.md) | A successful process exit, native target, valid TSV and independent replay are separate checks. |

The [flop capacity frame](flop_capacity_stdin.rs) supplies the same board, amounts, weighted ranges and street menus to the census, uniform audit and wide progress commands. Each caller supplies its tree ceiling. Wide progress also checks its own bank budget before constructing the trainer.

## Change and measure one thing at a time

Run [Reproduce](../../README.md#reproduce) for native build and tests. Use [CPU regressions](tests/) for legal topology and small reference policies, then the independent reader on the emitted bytes. Only a matched tree, same quality target, same output boundary and timed phases justify a speed ratio; see [benchmark identities](../../benchmarks/BASELINES.md).

**贡献提示。** 改动遍历、存储或更新规则时，先验证动作树、权重与边界拒绝行为，再看收敛和耗时。容量计数、固定策略验算、诊断训练和可重开的求解结果是四种不同证据。

## Platform memory guard (worker development only)

Windows x64 keeps the Job Object process **commit** ceiling. On GNU/Linux x86_64
and AArch64, the experimental Cargo feature `linux-native-guard` implements
only the independent CLI's explicit `--memory-limit BYTES`. It sets and reads
back both limits of `RLIMIT_AS` before dispatch. That is a **virtual address
space** ceiling including mapped files and thread stacks, not RSS, system
commit, or reserved RAM. Never install this process-wide, irreversible cap in
a desktop process; run a one-shot child. The worker refuses limits below its
startup footprint and never enlarges inherited soft or hard limits. Successful
installation does not promise a solve will fit. On cancellation kill/reap that
child and discard partial output; the caller's limits are independent.

Host-aware compact CPU admission (including a numeric compact budget) remains
**unavailable** on Linux: `/proc/meminfo` alone can overstate usable memory.
Before enabling it, reconcile host memory and commit policy, service/container
memory controller limits and usage for **all visible ancestors**, inherited
process limits and startup headroom. Reject unverified mount/namespace layouts;
re-read limits after capacity planning. On macOS ARM64 both the host probe and
hard enforcement still fail closed. A Mach page count alone cannot substitute
for a verified process guard. No GPU backend, product worker selection or
platform packaging is enabled by this feature.

Focused future verification on a 64-bit GNU/Linux runner (no solver execution):
`cargo test --manifest-path src/cpu/Cargo.toml --features linux-native-guard --test linux_native_memory`.
The test lowers only a short-lived child process's limit and checks both
allocation refusal and unchanged parent limits. Also verify launcher cancellation,
cgroup headroom (including a constrained parent behind an unrestricted child),
and a correctly pinned native CLI build before advertising Linux product support.
