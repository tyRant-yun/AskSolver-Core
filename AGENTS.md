# AskSolver Core

Start with the project overview and engineering guide. Follow the user's language. / 先读项目首页和工程导航，使用用户当前的语言。[English](README.md) · [中文](README.zh-CN.md) · [Engineering guide / 工程导航](docs/README.md)

1. Before editing, check the repository root, branch, HEAD, worktrees and existing changes. Use disjoint paths for concurrent work and fresh outputs under `target/`. / 编辑前确认根目录、分支、HEAD、工作树和已有改动。并行任务使用互不重叠的路径，输出写入 `target/` 下的新目录。
2. Keep game rules in the IR and engines. Use 100 cbb per bb. Preserve physical hand weights, blockers, action order, rounding, all-ins and limits. Aggregate compatible opponent hands before choosing a best response. / 规则放在 IR 和引擎中。100 cbb 等于 1 bb。保留实体手牌权重、阻断、行动顺序、取整、全下与上限。最佳回应先聚合相容对手手牌，再选动作。
3. Use versioned launch settings. Preserve historical evidence and independent checks. Explain changes to CLI, archive, build identity or policy semantics. / 使用版本化启动参数，保留历史证据与独立校验，说明 CLI、存档、构建身份或策略语义的变化。
4. Follow the risk-based validation and PR workflow. Run GPU timing jobs serially. Report actual checks, gaps and limits. / 按风险分阶段验证并走 PR 流程。GPU 正式计时串行，报告实测、未测项和局限。[Contributing / 贡献指南](CONTRIBUTING.md)
5. Keep both homepages aligned and link published evidence from the experiment catalog. Keep private ranges, raw archives, device IDs, machine paths and local coordination records out of the public tree. / 对齐两份首页，从实验目录链接发布证据。私有范围、原始存档、设备标识、本机路径和协调记录留在本机。

6. Before implementation and PR, trace the relevant prior decisions and benchmarks, not merely their names. Complete the [PR template](.github/pull_request_template.md): Know Why, Know How, evidence applicability, preserved guarantees, actual validation, and unknown risks. Use [Engineering lessons](benchmarks/ENGINEERING-LESSONS.md) and [中文工程复盘](benchmarks/ENGINEERING-LESSONS.zh-CN.md). Never infer wide end-to-end performance from a small functional test or silently reintroduce a previously removed costly path. / 实施前追溯设计意图、复用机制及历史实验；PR 明确证据适用范围、受影响的历史门禁和未验证项。不得把小样本功能验收当宽树性能证明。
