# Contributing · 贡献指南

[English home](README.md) · [中文首页](README.zh-CN.md) · [Engineering guide / 工程导航](docs/README.md)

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

After development checks, push the task branch and open a GitHub PR, by default as a draft. Record the PR, HEAD SHA and validation results in the task record. Prepare it for merge after required CI and reviews pass. Obtain explicit authorization to merge, then verify the resulting remote `main` revision.

开发检查完成后推送任务分支并创建 GitHub PR，默认草稿。在任务记录中登记 PR、HEAD SHA 和验证结果。所需 CI 和评审通过后准备合并。合并须明确授权，合并后核验远端 `main` 提交。

## Submitting evidence · 提交证据

1. Describe one question, the control and the changed variable. Freeze inputs, physical combinations, hardware, action rules and quality denominator before timing. State which commands were actually run.
2. Give each result a stable ID in the catalog. Preserve refusals, fallbacks, precision changes, negative results, capped runs and the link to each original build. Replace superseded instructions with a pointer when the exact historical commands are still needed.
3. Keep full archives, raw ranges, device identifiers and local paths out of version control. Export allowlisted aggregates. Link runnable fixtures and distinguish an offline check from a hardware rerun.

1. 明确研究问题、对照和唯一变量。计时前冻结输入、物理组合、硬件、行动规则与质量分母，说明实际执行的命令。
2. 在目录中登记稳定编号，保留拒绝执行、回退、精度变化、失败、封顶和原始构建引用。仍需复现的旧命令用固定版本链接保存，当前说明只维护一份。
3. 原始策略档、私有范围、设备标识与本机路径留在本地。公开汇总按字段白名单导出，提供可运行的夹具，分开说明离线复核与硬件重测。
