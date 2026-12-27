<a name="research-index--研究索引"></a>

# Experiment index / 实验索引

[Engineering guide / 工程导航](../README.md) · [Benchmark atlas](../../benchmarks/README.md) · [中文图集](../../benchmarks/README.zh-CN.md) · [JSON catalog](catalog.json)

## Archived experiment generations / 历史实验归档

[Archive decisions and exact recovery / 归档决策与恢复](archive-0da8eb11.md) · [SHA-256 inventory / 完整摘要清单](archive-0da8eb11.json). Old reports and scripts remain at their immutable source commit; current dependencies and correctness fixtures are retained.

## Study S3

[Format / 格式](../../study/S3.md) · [Storage, query and precision results / 验收记录](../../study/S3-RESULTS.md)

## December CPU/GPU transport and storage research / 12月 CPU/GPU 传输和存储研究

- [Compact CPU capacity audit and adaptive checks](../../src/cpu/COMPACT.md) and [opt-in exact packed freeze](../../study/CPU-CANONICAL-FREEZE.md): zero-round planning and explicit transport/cadence with identical logical policy witness. Existing default selection is unchanged.
- [Three-action opponent reach fusion](../../benchmarks/compact_policy_fusion/README.md): bit-exact local kernel benchmark; not end-to-end speed evidence.
- [Lossless strategy-only archive](../../study/POLICY-LOSSLESS-RESEARCH.md), [bounded compression pipeline](../../study/POLICY-ARCHIVE-PIPELINE.md) and [separately requested fixed-policy metrics](../../study/POLICY-VIEW-RESEARCH.md): research layout, not a production S3 reader replacement.
- [Native GPU average archive](../GPU-PACKED-NATIVE-RESEARCH.md): explicit research worker mode, host-backed lifecycle proof; no new GPU hardware benchmark or product activation.

以上是独立研究/验证入口，已保留旧求解及旧档读取契约，不代表全部功能已成为产品默认。容量报价不是实际峰值；小型核测试不是宽范围求解性能；GPU新路径需真实设备及安装包验收。

## Published three-street benchmark / 发布三街基准

| Stage / 阶段 | Evidence / 证据 | Scope / 边界 |
| --- | --- | --- |
| W4 | [Report and reproduction](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) · [Paired data](../../benchmarks/tts/w4/results/measurements.json) | Two development flops, verified time through first root query, same-tree half NashConv ≤ 0.1% of root pot. / 两张开发牌，确认同树半 NashConv ≤ 根底池 0.1% 并重开首查。 |
| W1–W3 | [Stage record](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md) | Fixed-work kernel diagnostics, then quality-triggered checkpoints. W3 deep run capped above its 0.03% target. / 固定工作量内核诊断及精度检查点，W3 深度档在 0.03% 目标之上封顶。 |
| W5–W6 | [Follow-up research](../../research/README.md) | New studies with their own evidence and scope. / 后续研究各自记录证据与边界。 |

## P1 · HU flop pricing / 单次加注底池的翻牌金额

[P1 report / 实验报告](https://github.com/tyRant-yun/AskSolver-Core/blob/4e81cc22e38f1442bb6451672c721ef1353efdb5/benchmarks/flop_pair/REPORT.zh-CN.md) · [Reproduction / 复核与重跑](p1-flop-pricing.md) · [Evidence / 证据](../../benchmarks/flop_pair/results/tables/routes.csv)

Two-price search after a BB check, matched work and wall limits, a streamed common best response and separate retraining of rejected pairs. / 固定大盲过牌后的首注节点。对照同等工作量与时间上限的两种寻价方法，在联合树流式复验最佳回应，另对未入选的组合从零重训。

## ART8 · Raked GPU solves / 含抽水 GPU 求解

[G6](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G6.md) measures mixed-precision river training, memory trade-offs and paired timings on three development inputs. / G6 用三组开发牌对照 TexasSolver GPU，并检查显存布局与训练精度对速度的影响。

[G5](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G5.md) compares reach propagation and regret discounting on 3BP1, BIG2 and SRP1 and reviews other GPU solvers on the G4 inputs. / G5 在三组开发牌上区分到达传播与收敛变化，另用 G4 完整成绩对照其他 GPU 求解器。

[G4](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G4.md) · [G1](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/README.md) · [G1 中文](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/README.zh-CN.md) · [G2](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G2.md) · [G3](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G3.md). G1 and G4 cover all eight external inputs. G2 and G3 evaluate 3BP1 and BIG2 only. The solve clock stops at the first qualifying checkpoint, before offline replay and export. / G1 与 G4 覆盖八组外部配置，G2 与 G3 只测 3BP1、BIG2。计时截至首次检查达标，独立复算与导出另计。

## Earlier and proposed work / 历史与拟议工作

| ID | Evidence / 证据边界 |
| --- | --- |
| [WT-01](WIDE-TURN.md) | Wide turn with identical DCFR output bytes, one cold observation per route. / 宽转牌 DCFR 导出逐字节一致，每路线一次冷启动。 |
| [WT-02](WIDE-TURN.md#follow-up--后续实验wt-02) | Proposed control for scratch reuse and copies. / 缓冲复用和拷贝开销的拟议协议。 |
| [CPU-AUDIT-M14 / M15](../../benchmarks/ENGINEERING-LESSONS.md) | Paired frozen-policy audits with separate baselines. [中文复盘](../../benchmarks/ENGINEERING-LESSONS.zh-CN.md) |
| [Hybrid CPU policy values](../../study/POLICY-HYBRID.md) | Admission, resumable frontier checks and paired [reader evidence](../../benchmarks/ENGINEERING-LESSONS.md). [中文复盘](../../benchmarks/ENGINEERING-LESSONS.zh-CN.md) |
| [SRP-CAP](SRP-DEPTH-WIDTH-ACCEPTANCE.md) | Tree census and guarded run without a qualifying archive. / 结构普查及受限试跑，无达标存档。 |
| [RIVER-FIRST-QUERY](../../benchmarks/HEAD-TO-HEAD.md) | Fresh-process pairs on a six-node river. / 六节点河牌冷进程配对。 |
| [GPU-TERM](../../benchmarks/README.md#gpu) | Eight-row terminal batch per seat. / 每席八行终局微基准。 |
| [Historical CUDA and product trials](../../benchmarks/RESEARCH-RESULTS.md) | Capacity corrections, device-resident solves, product probes and unmeasured proposals. / 容量校正、显存常驻求解、产品探针和未测提案。 |

For each report, identify the measured build separately from the evidence checkout. Record the frozen game, algorithm, quality gate, timing boundaries and failure cases. State which inputs are public and distinguish replaying evidence from running the solver again. / 每份报告记录被测构建、冻结博弈、算法、质量目标、计时边界和失败样本。标明公开输入，区分复核证据与重新求解。
