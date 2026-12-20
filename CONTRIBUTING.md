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

## Local checks · 本地验证

Use Python 3.11+ and Git from the repository root. The commands below use only the standard library. They read public evidence without allocating a GPU. See the [solver gate](tools/solver-gate/README.md) for the locked Rust suites and [worker guide](cuda/worker/README.md) for the Windows host checks.

在仓库根使用 Python 3.11 以上和 Git。以下命令仅依赖标准库和公开记录，无需 GPU。Rust 锁定测试见[可信基线](tools/solver-gate/README.md)，Windows 主机测试见[执行器](cuda/worker/README.md)。

```sh
python -B tools/repository/check.py
python -B tools/repository/test_check.py
python -B tools/research-index/check.py
python -B tools/research-index/test_check.py
python -B benchmarks/framework/test_tts_config.py
python -B benchmarks/tts/verify.py
python -B benchmarks/tts/w4/verify.py
python -B research/verify.py
python -B research/test_verify.py
```

Optional profiling tests look for `v01-wide-32/` and `w2-board/A1/` under `target/`. Set `RIVERLINE_EVIDENCE_ROOT` to a different local results directory to run them against retained historical metadata. The public fixtures work without it.

性能工具的可选测试默认从 `target/` 下读取 `v01-wide-32/` 和 `w2-board/A1/`。可用 `RIVERLINE_EVIDENCE_ROOT` 指定其他本地历史结果目录。公开夹具不需要设置这个变量。

## Submitting evidence · 提交证据

1. Describe one question, the control and the changed variable. Freeze inputs, physical combinations, hardware, action rules and quality denominator before timing. State which commands were actually run.
2. Give each result a stable ID in the catalog. Preserve negative results, capped runs and the link to each original build. Replace superseded instructions with a pointer when the exact historical commands are still needed.
3. Keep full archives, raw ranges, device identifiers and local paths out of version control. Export allowlisted aggregates. Link runnable fixtures and distinguish an offline check from a hardware rerun.

1. 明确研究问题、对照和唯一变量。计时前冻结输入、物理组合、硬件、行动规则与质量分母，说明实际执行的命令。
2. 在目录中登记稳定编号，保留失败、封顶和原始构建引用。仍需复现的旧命令用固定版本链接保存，当前说明只维护一份。
3. 原始策略档、私有范围、设备标识与本机路径留在本地。公开汇总按字段白名单导出，提供可运行的夹具，分开说明离线复核与硬件重测。
