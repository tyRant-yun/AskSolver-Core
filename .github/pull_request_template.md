## Problem and outcome / 问题与目标
<!-- What user or engineering outcome changes? Scope and explicit non-goals. / 用户问题、交付范围、明确不做什么。 -->

## Know why — decision context / 为什么
<!-- Link relevant ADRs, previous decisions/PRs and benchmarks. State the original design intent, constraints, and applicability to this change; if none applies, explain why. Do not copy old timings as new evidence. / 引用历史决策、实验；说明为什么做、为什么不是已有另一条路径，以及旧证据适用范围。 -->

## Know how — implementation and trade-offs / 如何做
<!-- Core files/functions/interfaces, reused mechanisms and guarantees, alternatives declined and reasons. State migration and compatibility boundaries, data/quality/security/latency trade-offs, and whether any previous solution is superseded or can regress. / 列核心实现、复用的机制、取舍、历史问题不会重新出现的理由。 -->

## Evidence traceability / 证据与适用性
<!-- Record exact PR HEAD, component pins, relevant dataset/fixture and hardware, expected vs observed behavior, timing/quality definitions, source and receipt. Different trees/precision/archives or synthetic fixtures are distinct evidence, not equivalent. / 对应实验版本、真实输入规模、计量边界、结论与限制。 -->

## Acceptance and regression / 验收与回归
<!-- Commands + results or linked CI/real rendered usage; which impact-selected checks are required and why others are not run. For solver performance, give per-stage baseline/candidate and representative wide evidence or mark unverified; for user-facing behavior, validate the actual product path. Include negative, cancel, recovery and compatibility as applicable. / 不仅列绿色测试；说明实际可验收的结果及不存在的证据。 Never claim unexecuted checks. -->

## Risks, unverified items, and rollout / 风险、未证实项与发布
<!-- State remaining gaps, risks, rollout/default changes, and rollback/recovery. A PR merge is not a release. For doc-only or trivial changes, short N/A with rationale is acceptable. / 未通过门禁不能宣称已交付。 -->
