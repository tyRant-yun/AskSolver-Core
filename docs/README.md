<a name="documentation-map--文档导航"></a>

# Engineering guide / 工程导航

[English home](../README.md) · [中文首页](../README.zh-CN.md) · [Experiment index / 实验索引](research/README.md)

<a id="start-with-your-question--按问题查阅"></a>
<a id="工程主线"></a>
<a id="engineering-sequence"></a>

## Engineering sequence / 工程主线

| Task / 任务 | Read / 入口 | Check / 核对 |
| --- | --- | --- |
| Define a matched game / 冻结同一博弈 | [IR](research/ir-protocol.md) · [Comparison protocol](../benchmarks/HEAD-TO-HEAD.md) | Both weighted physical ranges, blockers, chance and legal amounts. / 双方带权实体手牌、阻断、发牌和合法筹码额。 |
| Train and verify / 训练与复验 | [Algorithms](research/ALGORITHMS.md) · [Independent oracle](../tests/oracle/RIVER-CROSSCHECK.md) | Update rule, average policy and seatwise best-response gains. / 更新规则、平均策略和各席最佳回应增益。 |
| Inspect CPU or GPU paths / 查找 CPU 或 GPU 路径 | [CPU map](../src/cpu/README.md) · [CUDA map](../cuda/README.md) | Public tree, reach propagation, terminal evaluation and audit. / 公共树、到达权重、终局和验算。 |
| Validate an archive and first query / 验证存档和首查 | [CPU export](../src/cpu/EXPORT.md) · [Worker protocol](../cuda/worker/PROTOCOL.md) | Match the archive to its inputs and verify the result after reopening. / 核对存档与输入，再验证重开查询。 |
| Query paired seats / 两席配对查询 | [Paired view](../benchmarks/sizing/paired_policy.py) · [GPU comparison](../benchmarks/sizing/test_sizing.py) | Read each seat’s policy on shared histories and check against separate legal trees. / 在共同行动历史上读取各席策略，与分别构建的合法树对照。 |
| Measure capacity and latency / 测量容量与延迟 | [Acceptance](research/acceptance.md) · [Benchmark method](../benchmarks/PROTOCOL.md) · [W4](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) | Record estimated and observed memory, quality, save and first query separately. / 分列估算和实测内存、精度、落盘和首查。 |

## Source and maintenance / 来源与维护

[Architecture](research/architecture.md) · [Source provenance](research/source-provenance.md) · [Reference implementations](OPEN-IMPLEMENTATIONS.md) · [Postflop Solver source review](research/postflop-source-review.md) · [Correctness gate](../tools/solver-gate/README.md)

[Benchmark atlas](../benchmarks/README.md) · [中文图集](../benchmarks/README.zh-CN.md) · [Historical evidence / 历史证据](../benchmarks/RESEARCH-RESULTS.md) · [Engineering timing boundaries / 工程计时口径](research/ENGINEERING-REFERENCE-NUMBERS.md)
