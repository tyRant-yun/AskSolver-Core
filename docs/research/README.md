<a name="research-index--研究索引"></a>

# Experiment index / 实验索引

[W1–W4 research / 阶段研究](../../benchmarks/tts/STAGE.md) · [W4 research note / 调研备忘录](../../benchmarks/tts/w4/research.zh-CN.md)


[Device-resident two-size baseline / 双尺度全显存基线](../../benchmarks/resident_two/README.en.md) · [中文](../../benchmarks/resident_two/README.md) · [Earlier GPU expansion stage / 此前 GPU 扩展](../../benchmarks/GPU-EXPANSION-STAGE-20261213.md)

[工程导航 / Engineering guide](../README.md) · [Benchmark atlas](../../benchmarks/README.md) · [中文图集](../../benchmarks/README.zh-CN.md) · [JSON catalog](catalog.json)

按工程阶段查找报告；稳定编号连接结论、图和机器可读数据。实测、结构清点、未达标和未测是不同状态；图表可重绘也不表示原始试验可复跑。 / Browse by engineering stage. A reproducible chart is not necessarily a reproducible timing run.

## Definition and verification / 游戏定义与验证

[IR & units](ir-protocol.md) · [CFR / CFR+ / DCFR](ALGORITHMS.md) · [Independent oracle](../../tests/oracle/RIVER-CROSSCHECK.md). These are comparison controls, not speed claims. / 这是建立可比性的条件，不是性能结论。

## CPU hot paths / CPU 热路径

| ID | Question / 问题 | Evidence boundary / 证据边界 |
| --- | --- | --- |
| [WT-01](WIDE-TURN.md) | Can traversal do less work at an identical saved policy? / 改变遍历能否少做计算而不改存档？ | One cold observation per route: replot the traces; exact private inputs not distributed. / 每路线单次冷启动，可重绘，原权重不公开。 |
| [CPU-AUDIT-M14](../../benchmarks/ENGINEERING-LESSONS.md), [CPU-AUDIT-M15](../../benchmarks/ENGINEERING-LESSONS.zh-CN.md) | How much verified work can be shared in an audit? / 精度验算有哪些可合并的计算？ | Frozen-policy pairs, audit only, separate baselines. / 冻结策略配对，只计审计，两组各有独立基线。 |
| [WT-02](WIDE-TURN.md#follow-up--后续实验wt-02) | Can scratch reuse or fewer copies reduce work on the frozen reference? / 复用缓冲或减少拷贝能否降低冻结基线的开销？ | Published protocol proposal, no paired results under this ID. / 该编号是拟议协议，不将其它尝试算作本实验。 |

## Capacity and output / 容量与输出

| ID | Question / 问题 | Evidence boundary / 证据边界 |
| --- | --- | --- |
| [SRP-CAP](SRP-DEPTH-WIDTH-ACCEPTANCE.md) | How much does an initial check constraint change tree size? / 首次过牌限制能缩小多少结构？ | Census plus guarded reference attempt; no qualifying completed solve. / 结构普查含受限试跑，无达标存档。 |
| [RIVER-FIRST-QUERY](../../benchmarks/HEAD-TO-HEAD.md) | Does first-query time track solve-and-save time? / 首查和写档的快慢是否一致？ | Fresh-process pairs on a six-node fixture. / 只覆盖六节点冷进程配对。 |

## GPU

[GPU-TERM](../../benchmarks/README.md): per-seat eight-row batch on one device, terminal work only. / 每方八行的设备终局测试，不代表训练或全流程。见 [GPU 验收](../../benchmarks/PERFORMANCE-GPU-ACCEPTANCE.md)。

## Report structure / 报告结构

先写工程问题与备选实现，再公布控制变量、质量阈值、样本规模、计时边界和失败结果。记录各实验的真实二进制或提交；公开证据所在的提交不是被测构建的身份。链接代码、图、数据与脚本，区分能直接复跑、只能重绘和未测。 / Start with the engineering choice, then specify the control, quality gate, sample size, timing boundaries and failures. Identify measured builds separately from the evidence checkout. Link code, figures, raw data and the runner.
