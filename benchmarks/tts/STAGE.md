# W1–W4 · 三街达标首查 / Three-street time to first query

[W4 发布基准 / Published benchmark](w4/README.md) · [W5、W6 后续研究 / Follow-up research](../../research/README.md)

## 结论

W4 在 RTX 4070 SUPER 上固定 W2 训练图。两张合成开发牌均为 671×451 个组合、20 bb 根底池、90 bb 有效后手和 1,150,908 个公共节点，GPU 进程本地峰值约 4,369 MiB。以根底池 0.1% 同树半 NashConv、独立 CPU FP64 复验及实际重开后的首个根查询为终点。每张牌按 A1 B1 B2 A2 运行，A 为 γ=2，B 为 γ=3，每种配置各两次。

| 公共牌 | γ=2 平均秒 | γ=3 平均秒 | 耗时降幅 | γ=3 达标轮数 |
| --- | ---: | ---: | ---: | ---: |
| Q♠ 9♠ 4♥ | 121.36 | 106.09 | 12.58% | 464 |
| 8♥ 7♦ 2♣ | 75.74 | 66.39 | 12.35% | 256 |

仅 8♥ 7♦ 2♣ 进入 90 秒，两张都未进入 30 秒。两张开发牌上的观察不能估计其他牌面的提速。传播候选保留了位级差分和受外部负载干扰的固定 32 轮对照，现有计时未验证加速。γ=4 单次探索、受干扰批次的拒绝和 W3 深度档封顶都保留。W3 深度档未通过 0.03% 质量门槛，174.60 秒是该次尝试的耗时。常规 worker 仍用 tile，W4 的配对仍以 γ=2 为对照。

## 证据与复核

| 阶段 | 证据 |
| --- | --- |
| W1、V-01、W2 | [融合摊牌、固定轮数与 CUPTI 归因](W2.md) · [公开 W2 汇总](results/w2.json) |
| W3 | [工作稿](paper.zh-CN.md) · [收敛图和公开数据](README.md) |
| W4 | [工作稿](w4/paper.zh-CN.md) · [图、复核与重测](w4/README.md) · [调研备忘录](w4/research.zh-CN.md) |

在仓库根目录用 Python 3.11+ 执行。以下命令只读取仓库中的合成输入和脱敏证据，无需 GPU、第三方包或历史输出。两份绘图脚本可重绘 SVG。

~~~sh
python -B benchmarks/tts/verify.py
python -B benchmarks/tts/test_verify.py
python -B benchmarks/tts/w4/verify.py
python -B benchmarks/tts/w4/test_w4.py
python -B benchmarks/tts/w4/analyze.py
~~~

重做硬件实验时，先沿 [W3 复现指南](README.md#从源码复现)准备依赖、构建并验证 W2 输入与内核，再按 [W4 重测步骤](w4/README.md#从源码重测)另起目录。历史原始回执、逐手策略档和运行队列留在原实验环境。

## English summary

W4 measured time to a verified first root query on two synthetic development flops on an RTX 4070 SUPER. Each used 671×451 combinations, a 20 bb pot, 90 bb effective stacks, and 1,150,908 public nodes. Peak local GPU process memory was about 4,369 MiB. The W2 training graph was fixed. Success required same-tree half NashConv at or below 0.1% of the root pot, independent CPU FP64 verification, and a query after reopening the archive. Each flop used ABBA ordering with two runs per setting. Moving from γ=2 to γ=3 reduced mean elapsed time from 121.36 s to 106.09 s on Q♠ 9♠ 4♥ and from 75.74 s to 66.39 s on 8♥ 7♦ 2♣. Only the latter met 90 s. Both missed 30 s. The propagation experiment established numerical agreement on the tested cases. Its disturbed timings did not establish a speedup.

Read the [fixed-work diagnostics](W2.md), [W3 working paper](paper.zh-CN.md), or [W4 working paper](w4/paper.zh-CN.md). Use the commands above to verify the published data offline. For a new Windows CUDA run start with the [W3 setup](README.md#从源码复现) and continue with the [W4 reproduction steps](w4/README.md#从源码重测).

## 代码导读

1. [W4 达标回执](../profiling/w4/experiment.py) 把 FP64 审计、清单绑定的首查和外层墙钟串起来。试把已达标行的首查耗时改为 0，检查[离线复核](w4/verify.py)是否拒绝。
2. [传播替换](../profiling/w4_reach.py) 中的 `layer_plan` 与 `install` 只替换训练图中匹配的打包层。核对一层里动作数和父节点规模怎样影响重复求和次数。
3. [权重递推](w4/analyze.py) 中的 `weights` 根据每轮保留系数递推历史质量权重。用[同树记录](w4/results/measurements.json)对照第 192 至 224 轮，比较两席偏差与该区间的平均权重。
