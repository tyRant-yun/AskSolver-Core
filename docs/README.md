<a name="documentation-map--文档导航"></a>

# Engineering guide / 工程导航

[W1–W4 research / 阶段研究](../benchmarks/tts/STAGE.md) · [Windows CUDA worker](../cuda/worker/README.md)

[English home](../README.md) · [中文首页](../README.zh-CN.md) · [Experiment index / 实验索引](research/README.md) · [Benchmark atlas](../benchmarks/README.md) · [中文图集](../benchmarks/README.zh-CN.md)

<a name="start-with-your-question--按问题查阅"></a>

## 工程主线

**1. 定义同一局游戏。** 当两条实现接受相同的下注标签，却使用不同的有效行动和权重，时间对照没有明确对象。用 [IR 与筹码单位](research/ir-protocol.md) 固定局面和行动语义，再按[对照协议](../benchmarks/HEAD-TO-HEAD.md)检查树、终局收益与精度；这一关比启动 benchmark 更重要。

**2. 验证策略与收敛。** 每轮做得更少，可能需要更多轮才能达标。先用[独立小局验算](../tests/oracle/RIVER-CROSSCHECK.md)核对结果，再看 [CFR、CFR+ 与 DCFR](research/ALGORITHMS.md) 如何改变更新和平均策略。宽转牌记录把规则对比与遍历消融分开，原因和方法见 [WT-01](research/WIDE-TURN.md)。

**3. 找出 CPU 真正的热路径。** 策略布局有利于连续扫描，也可能把另一段访问变慢；减少一次循环不一定减小总成本。沿[源码地图](../src/cpu/README.md)定位训练、终局和审计，再读[配对实验与未采用的方案](../benchmarks/ENGINEERING-LESSONS.zh-CN.md)。不要把局部优化相加当作整程提速。

**4. 从容量做到可查询。** 宽树先遇到的是状态大小和资源保护，但承载一棵树不等于能完成求解。先看[三街容量记录](research/SRP-DEPTH-WIDTH-ACCEPTANCE.md)，再分别读[转牌路径](../src/cpu/TURN.md)、[导出](../src/cpu/EXPORT.md)和[首次查询实验](../benchmarks/README.zh-CN.md)。状态精度、峰值提交量、存档字节和查询延迟分别回答不同问题。

**5. 判断 GPU 是否值得。** 终局批处理能降低设备开销，但主机与设备之间的传输、同步和落盘仍存在。用 [CUDA 实验入口](../cuda/README.md)定位实现，再以[同质量验收](../benchmarks/PERFORMANCE-GPU-ACCEPTANCE.md)判断收益是否覆盖整条链路。

## Engineering sequence

1. **Define a matched game.** [Tree IR and units](research/ir-protocol.md) fix legal actions and payoffs; the [paired protocol](../benchmarks/HEAD-TO-HEAD.md) also fixes weights and quality. Matching bet labels does not make two games equivalent.
2. **Verify strategy and convergence.** Start with the [independent oracle](../tests/oracle/RIVER-CROSSCHECK.md), then read the [algorithm comparison](research/ALGORITHMS.md) and the [wide-turn experiment](research/WIDE-TURN.md). A cheaper iteration can require more iterations.
3. **Find the CPU hot path.** Use the [CPU source map](../src/cpu/README.md) to find terminal evaluation, training and verification, then the [paired ablations and rejected candidates](../benchmarks/ENGINEERING-LESSONS.md) to understand why a change stayed or went.
4. **Make the result fit and remain queryable.** [Three-street capacity](research/SRP-DEPTH-WIDTH-ACCEPTANCE.md), [turn support](../src/cpu/TURN.md) and [export](../src/cpu/EXPORT.md) cover different stages. Report memory, successful completion, and first query independently.
5. **Find the GPU crossover.** Follow the [CUDA implementation notes](../cuda/README.md) and [matched-quality acceptance](../benchmarks/PERFORMANCE-GPU-ACCEPTANCE.md). Kernel time alone leaves out transfers, synchronization and persistence.

## Historical plans / 历史记录

[Source provenance / 来源](research/source-provenance.md) · [Reference implementations / 参考实现](OPEN-IMPLEMENTATIONS.md) · [Postflop Solver source review](research/postflop-source-review.md) · [Baseline identities / 对照组身份](../benchmarks/BASELINES.md)

[GPU execution proposal](research/GPU-FIRST-EXECUTION.md) records the design hypotheses; [earlier measurements](../benchmarks/RESEARCH-RESULTS.md) records the experiments and their limits. / 设计假设与实测结论分别留档。

## Evidence and maintenance / 证据与维护入口

| Question / 要解决的问题 | Evidence or rule / 入口 |
| --- | --- |
| How do we know two runs were comparable? / 怎样判断两次试验是否可比？ | [Protocol](../benchmarks/PROTOCOL.md) defines the comparison contract; [baseline identities](../benchmarks/BASELINES.md) distinguish measured executables from upstream source. |
| Why was a CPU optimization retained or rejected? / CPU 优化为何保留或撤销？ | [Engineering case studies](../benchmarks/ENGINEERING-LESSONS.md) · [中文工程复盘](../benchmarks/ENGINEERING-LESSONS.zh-CN.md) · [paired evidence](../benchmarks/README.md). |
| Which older numbers are still useful? / 历史数字还能说明什么？ | [Historical results](../benchmarks/RESEARCH-RESULTS.md) retain observations; [engineering reference numbers](research/ENGINEERING-REFERENCE-NUMBERS.md) explain when each timing boundary still applies. |
| What remains experimental? / 哪些仍是拟议或未测？ | [Acceptance scope](research/acceptance.md) states the required evidence; [GPU execution proposal](research/GPU-FIRST-EXECUTION.md) states the hypotheses; the [research index](research/README.md) distinguishes proposed, measured and incomplete work. |
| How do changes enter the repository? / 改动如何进入仓库？ | [Correctness gate](../tools/solver-gate/README.md) explains the separation between trusted baseline and candidate. |
