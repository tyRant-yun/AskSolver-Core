# Contributing · 贡献指南

[English home](README.md) · [中文首页](README.zh-CN.md) · [Engineering guide / 工程导航](docs/README.md)

## Welcome · 欢迎参与

AskSolver Core owns the native solver and research evidence. Product and AI-coach changes belong in [AskSolver](https://github.com/tyRant-yun/AskSolver); practice opponents and their evaluations belong in [AskSolver Bot](https://github.com/tyRant-yun/AskSolver-Bot). Explore the [shared roadmap](https://github.com/tyRant-yun/AskSolver/blob/main/ROADMAP.md), not a promised release schedule.

AskSolver Core 负责原生求解器及其研究证据。产品与 AI 教练在 [AskSolver 主仓](https://github.com/tyRant-yun/AskSolver) 开发，练习对手及其评测在 [AskSolver Bot](https://github.com/tyRant-yun/AskSolver-Bot) 开发。[共同路线图](https://github.com/tyRant-yun/AskSolver/blob/main/ROADMAP.md)说明开放探索方向，而非承诺交付时间。

## Choose a contribution · 选择贡献方式

| Entry / 入口 | Where to start / 从哪里开始 |
| --- | --- |
| No build / 无需构建 | Read the [published evidence](docs/research/README.md), verify links, review definitions, or check the [offline public fixtures](README.md#offline-evidence-checks) with Python. / 核对文档链接、术语与公开证据，或使用 Python 独立复核公开夹具。 |
| Core implementation / 内核开发 | Use the [engineering guide](docs/README.md) to locate the owner, then follow the [CPU](src/cpu/README.md) or [CUDA](cuda/README.md) entry points. / 按工程导航确定模块，再进入 CPU 或 CUDA 的局部开发与验证。 |
| Research and replication / 研究与复现 | Explore the [published benchmarks](benchmarks/README.md) and the [research catalog](docs/research/catalog.json); define a controlled question first. / 先阅读公开基准与实验目录，确定一个可控的问题。 |

Open-ended ideas, papers, trade-offs and exploratory findings belong in the main [AskSolver Discussions](https://github.com/tyRant-yun/AskSolver/discussions). Report concrete Core bugs or proposed tasks in [Core Issues](https://github.com/tyRant-yun/AskSolver-Core/issues), linking any relevant discussion, fixture, reproduction or evidence. For cross-repository work, link the corresponding issue rather than duplicating it. Small fixes and documentation corrections can go straight to a PR from a fork or branch. Discuss major features, solver algorithms, storage formats and contract changes before implementation; a proposal or a reproducible negative result can be a useful contribution on its own.

开放想法、论文、取舍和探索结果在主仓 [AskSolver Discussions](https://github.com/tyRant-yun/AskSolver/discussions) 讨论。具体内核故障或可执行事项提交至 [Core Issues](https://github.com/tyRant-yun/AskSolver-Core/issues)，并链接相关讨论、夹具、复现或证据；跨仓变更关联对应事项，不重复登记。小型修复和文档修正可直接通过 fork 或分支提交 PR。重大特性、求解算法、存储格式和契约修改应在实现前讨论；设计提案或可复现的失败结果本身也有价值。

Follow the shared [contribution guide](https://github.com/tyRant-yun/AskSolver/blob/main/CONTRIBUTING.md) and [code of conduct](https://github.com/tyRant-yun/AskSolver/blob/main/CODE_OF_CONDUCT.md); for suspected security vulnerabilities use the [shared security policy](https://github.com/tyRant-yun/AskSolver/blob/main/SECURITY.md), not a public issue or discussion containing sensitive details.

遵守共同[贡献指南](https://github.com/tyRant-yun/AskSolver/blob/main/CONTRIBUTING.md)和[社区行为规范](https://github.com/tyRant-yun/AskSolver/blob/main/CODE_OF_CONDUCT.md)。怀疑存在安全漏洞时，按[共同安全政策](https://github.com/tyRant-yun/AskSolver/blob/main/SECURITY.md)处理，不将敏感细节发到公开 Issue 或 Discussion。

## Choose the owner · 确定修改位置

| Change / 变更 | Authoritative source / 权威入口 | Companion checks / 配套检查 |
| --- | --- | --- |
| Game rules and units / 游戏与单位 | [IR](docs/research/ir-protocol.md), [CPU](src/cpu/README.md), [worker](cuda/worker/PROTOCOL.md) | Independent small games and action boundaries / 独立小局与行动边界 |
| TTS launch options / 实验启动参数 | [Versioned configuration](configs/tts-v1.json), [loader](benchmarks/framework/experiment_config.py) | Frozen W3/W4 verifiers, fresh output paths / 冻结复核器与全新输出路径 |
| Measurements / 实测 | [Catalog](docs/research/catalog.json), [reports](research/README.md) | Inputs, stop reason, FP64, query and time boundary / 输入、停止、复验、查询与计时边界 |
| Navigation / 导航 | [English](README.md) and [中文](README.zh-CN.md) | Match sections, commands, units and published metrics / 对齐章节、命令、单位和公开数据 |

Keep production dependencies directed toward game rules and execution. New experiments may import worker code. Worker code must run without research packages. Keep the validation fixtures independent of candidate configuration. A changed source fingerprint identifies a new build even when it produces the same strategy.

运行时依赖指向规则与执行层。实验可以引用 worker，worker 应能脱离实验目录运行。验收夹具独立于候选配置。即使最终策略相同，源码指纹变化也要记录新构建身份。

## Validation by stage · 分阶段验证

| Stage / 阶段 | Checks / 检查 |
| --- | --- |
| Development / 开发 | Run the smallest targeted checks once after completing a batch of risky behavior changes. Check affected links for prose-only edits. Skip checks when the change has no test impact. Avoid repeating tests after each edit. / 一批有风险的行为改动收尾时，做一次最小定向轻测。纯说明只查受影响的链接。没有验证影响可跳过。避免每次编辑都重跑。 |
| Pull request / PR | Reuse applicable results for the same HEAD SHA and conditions. Run necessary lightweight checks across affected modules and complete the required CI. Preserve trusted baselines, frozen fixtures and independent verification. / 复用同一 HEAD SHA、相同条件下适用的结果。补做必要的跨模块轻查，完成仓库要求的 CI。保护可信基线、冻结夹具和独立复验。 |
| Release candidate / 上线候选 | Schedule full suites, hardware runs, heavy performance measurements and compatibility or migration checks in one pass as risk warrants. Rerun affected checks when the candidate or relevant conditions change. / 按风险集中执行全量测试、实机、重型性能和兼容或迁移检查。候选或相关条件变动时，按影响重跑。 |

Keep independent correctness checks, meaningful boundaries, failure paths and historical regressions. Remove tests that derive expected results from the candidate or simply repeat other checks or implementation details without covering distinct behavior.

保留独立正确性、有效边界、故障路径和历史回归。删减从候选自身推导预期的测试，以及只重复其他检查或实现细节且未覆盖独立行为的测试。

- From the repository root, use `python -B tools/repository/check.py` for navigation and publication boundaries and `python -B tools/research-index/check.py` for catalog changes. Both use Python 3.11+ and Git. / 在仓库根用 Python 3.11 以上和 Git 运行相应命令，分别检查导航与发布边界、实验目录。
- Run the affected Rust crates independently. Cover host and reader paths for worker changes that affect both. / 分别验证受影响的 Rust crate。worker 改动同时影响主机与读取器时，两条路径都要覆盖。[Solver gate / 可信门禁](tools/solver-gate/README.md) · [Windows worker](cuda/worker/README.md)
- Optional historical profiling checks look for `v01-wide-32/` and `w2-board/A1/` under `target/`. Set `RIVERLINE_EVIDENCE_ROOT` to point them to a different results directory. Public fixtures run without it. / 性能工具可选的历史检查默认读取 `target/` 下的两个目录。可用 `RIVERLINE_EVIDENCE_ROOT` 指定其他结果目录。公开夹具可直接运行。

## Pull requests · 拉取请求

AI-assisted contributions are welcome. Authors remain responsible for understanding the implementation, reviewing the changed code, and validating the results. Before substantial changes, explain the problem and why the proposed approach is needed (**Know Why**), how it fits the existing design and which alternatives or prior experiments informed it (**Know How**). State affected behavior and interfaces, link targeted independent evidence or reproducible commands, and identify what was not run or remains uncertain. Small changes may explain these points briefly.

欢迎借助 AI 贡献代码，但作者必须理解实现、审查变更并对验收结果负责。实质变更前说明问题及方案理由（**Know Why**）、与已有设计的关系及参考的替代方案或既有实验（**Know How**）。写明受影响的行为和接口，链接有针对性的独立证据或可复现命令，并标记未运行或仍不确定的事项。小改动用简短说明即可。

PRs reuse the evidence on the candidate. The research workflow selects affected checks and supports a full manual replay. Solver correctness uses the trusted base for non-Markdown changes. Merge with authorization and verify remote main.

PR 复用候选证据。研究检查按影响选择，可手动全量重放。纯 Markdown 变更跳过 Rust，其他改动使用可信基线。获授权合并后核验远端 main。

## Submitting evidence · 提交证据

1. Describe one question, the control and the changed variable. Freeze inputs, physical combinations, hardware, action rules and quality denominator before timing. State which commands were actually run.
2. Give each result a stable ID in the catalog. Preserve refusals, fallbacks, precision changes, negative results, capped runs and the link to each original build. Replace superseded instructions with a pointer when the exact historical commands are still needed.
3. Keep full archives, raw ranges, device identifiers and local paths out of version control. Export allowlisted aggregates. Link runnable fixtures and distinguish an offline check from a hardware rerun.

1. 明确研究问题、对照和唯一变量。计时前冻结输入、物理组合、硬件、行动规则与质量分母，说明实际执行的命令。
2. 在目录中登记稳定编号，保留拒绝执行、回退、精度变化、失败、封顶和原始构建引用。仍需复现的旧命令用固定版本链接保存，当前说明只维护一份。
3. 原始策略档、私有范围、设备标识与本机路径留在本地。公开汇总按字段白名单导出，提供可运行的夹具，分开说明离线复核与硬件重测。
