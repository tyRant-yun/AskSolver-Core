# Riverline Solver 性能研究

[W1–W4 阶段研究](tts/STAGE.md) · [W3 精度检查点](tts/README.md) · [W4 首查配对结果](tts/w4/README.md)


[双尺度三街全显存基线](resident_two/README.md) · [此前 GPU 扩展阶段](GPU-EXPANSION-STAGE-20261213.zh-CN.md)

[English](README.md) · **简体中文** · [项目首页](../README.zh-CN.md) · [对照组定义](BASELINES.md)

[宽范围三街 CUDA 研究](GPU-WIDE-THREE-STREET-20261212.zh-CN.md)：显存布局、终局算子、同条件容量与收敛，以及结论边界。

[下注树容量校正与存档台账](GPU-CAPACITY-LEDGER-20261212.zh-CN.md)：校正 OOP 菜单、低 SPR 全下，并区分实测、估算与存档成本。


## 研究问题

在**同一棵翻后行动树、同一精度**下，自研 Solver 能否更快把可查询的策略交给用户，或者用更少的内存？这里研究的是两名玩家仍有资格争夺底池的无限注德州翻后求解。只看迭代速度会漏掉收敛差异；只看求解结束会漏掉存档和查询；只看缩小后的树则改变了问题本身。

**现有证据：** 有局部验算与遍历的提速，也有小河牌研究的延迟改善；尚不能据此宣称自研 Solver 在宽范围大树上更快，或 GPU 已经端到端胜过 CPU。

## 背景和方法

本文的 **Postflop Solver 对照组**是 Riverline 基于开源 `b-inary/postflop-solver@9d1509f` 封装的历史 CPU 构建，不是上游原版二进制。自研 CPU、历史 CUDA 和当前独立 CUDA 实验也分别记录，不跨组拼倍率。

比较前固定公共牌、双方实体手牌及权重、底池、有效筹码、下注与加注菜单、筹码舍入和发牌规则。达标指标用**半 NashConv**，即双方各自对冻结对手策略做最佳响应时，收益增量之和的一半。1 cbb = 0.01 bb；例如 20 bb 底池的 0.1% 是 2 cbb。只有在同一质量门槛下，才比较训练、落盘、重开和首次可查询的耗时；超时和拒绝照实保留。

[完整对照协议](HEAD-TO-HEAD.md) · [基准方法](PROTOCOL.md) · [研究索引](../docs/research/README.md)

<a id="先看四张图"></a>

## 五个工程问题

<a id="srp"></a><a id="1-博弈对齐与结构容量"></a>

### 1. 先确定树的范围，再谈求解

范围更宽、行动更多时，需要存储的决策会同时增加。在比较引擎之前，先确认同一棵树是否有条件进入求解。

**方法.** 固定 730 × 1,004 个有效组合。比较两棵三街单加注底池树：每街两档下注、最多一次加注；其一只限制 BB 首次行动必须过牌，保留面对下注时的加注。

![完整树与 BB 首次过牌树的公共节点和有效策略单元](figures/srp-capacity.zh-CN.svg)

**结果与边界.** 公共节点从 493 万降至 86 万；图中另用一组刻度展示有效策略单元。完整树未通过 2／3 GiB 预检；受限树通过对照组 3 GiB 压缩预检，但运行超时、未产出存档。这是缩减博弈范围，不是同树提速。

[原始数据](results/srp-capacity-summary.json) · [实验脚本](hu_srp_acceptance.mjs) · [补充证据](../docs/research/SRP-DEPTH-WIDTH-ACCEPTANCE.md)

<a id="quality"></a><a id="2-正确性与达标时间"></a>

### 2. 宽转牌：达到同一精度要多久

每秒迭代数只有结合收敛结果才有意义。遍历耗时减少和更新规则改善，应该分开验证。

**方法.** 自研组固定 576 × 407 个有效组合。横轴为训练秒数，纵轴为折合根底池百分比的半 NashConv（对数轴），只画实际采样点，目标是 0.1%。

![训练秒数与根底池归一化半 NashConv，目标线为 0.1%](figures/wide-turn-time-quality.zh-CN.svg)

**结果与边界.** 这次 CFR+ 未达标，两条实验 DCFR 路径均在 180 轮达标，TSV 逐字节一致。每条路径仅一次冷进程观测，整体耗时为 68.22 和 47.38 秒；对照组约 6.05 秒写出另一种原生存档。这些数字都不是首次可查询耗时。

[原始数据](results/wide-turn-training.csv) · [实验脚本](hu_wide_turn_trial.mjs) · [补充证据](results/wide-turn-summary.json)

<a id="audit"></a><a id="3-cpu-热点冻结策略验算与未采纳优化"></a>

### 3. CPU 验算：能否少做一遍，仍算出相同答案？

验算会对冻结策略重新计算期望收益与双方最佳响应。若耗时来自重复工作，合并后应该更快，但不该改变这些值。

**方法.** 冻结同一份 352 × 416 合成宽转牌策略。M14 用精确的牌力顺序扫描替代终局分桶；M15 让双方最佳响应共用一次遍历，策略期望收益仍单算。每阶段六组配对，各有自己的基线。

![各阶段六组验算耗时相对于各自基线的比值](figures/wide-turn-audit-pairs.svg)

**结果与边界.** 验算耗时的配对中位数分别下降 48.4% 和 34.0%，期望收益和双方最佳响应逐位一致。两项比例不能相加，也不能当作训练或产品提速。暂存复用和一项候选布局没有稳定收益。

[原始数据](results/wide-turn-audit-pairs.csv) · [绘图脚本](generate_audit_pairs_figure.py) · [补充证据](ENGINEERING-LESSONS.md)

<a id="query"></a><a id="4-内存存档与首查"></a>

### 4. 落盘和可查询，哪个更早？

求解器写完文件，并不代表前端已经能读出策略。小树计算很快，启动和重开反而可能决定用户等多久。

**方法.** 固定同一棵六节点河牌树，在 0.5 和 0.2 cbb 两个目标下各运行七组新进程配对。分别记录求解到存档、到根节点可读的时间；离线独立验算单列。

![两个精度目标下，存档完成与首次根节点可查询的配对中位数](figures/matched-river-pilot-20261211.svg)

**结果与边界.** 在 0.5 cbb 下，自研路径落盘较晚，但较早查到结果；这个顺序不能套到 0.2 cbb。测试采用普通系统文件缓存，回答的是小树交互延迟，不是大树吞吐。

[原始数据](results/matched-river-pilot-20261211.csv) · [实验脚本](matched_river_pilot.py) · [补充证据](HEAD-TO-HEAD.md)

<a id="gpu"></a><a id="5-gpu-证据"></a>

### 5. 先测 GPU 批处理，再谈 GPU 求解

终局单次工作量未必足以摊薄 GPU 启动成本。先测能否合并发射，再测整棵树，不用局部数字推断整局收敛。

**方法.** 在 RTX 4060 Laptop GPU 上将同一河牌的牌力、阻断数据与八行到达权重留在设备端。每个座位对比逐行八次发射和一次批量发射；初始化后各测七次。

![分别按座位比较逐行发射与八行批量发射的耗时中位数](figures/hu-3bet-cuda-terminal-batch-20261211.svg)

**结果与边界.** 设备耗时中位数：座位 0 从 0.246 降至 0.031 ms，座位 1 从 0.365 降至 0.049 ms。两种 GPU 路径的输出逐字节一致。受控到达权重不是训练策略；初始化、传输、训练及存档重开均不在该计时内。

[原始数据](results/hu-3bet-cuda-terminal-batch-20261211.json) · [实验脚本](hu_3bet_cuda_terminal_batch.py) · [补充证据](PERFORMANCE-GPU-ACCEPTANCE.md)

## 所有实验、图与原始数据

上面五张图是主线。下面逐图记录其余对照、测量边界，以及哪些尝试没有产物。

<details>
<summary>对照组翻牌收敛</summary>

![对照组翻牌收敛](figures/legacy-flop-convergence.svg)

对照组增加轮数后，策略质量如何变化？对数轴展示半 NashConv；这是对照组的采样曲线，不是自研结果。 [原始数据](results/legacy-flop-convergence.csv).

</details>

<details>
<summary>对照组翻牌更新耗时</summary>

![对照组翻牌更新耗时](figures/legacy-flop-update-times.svg)

累计耗时是每轮更新慢，还是少数验算拖长？用 `update_ms` 单看更新；本图不含验算。 [原始数据](results/legacy-flop-update-times.csv).

</details>

<details>
<summary>六节点河牌更新法消融</summary>

![六节点河牌更新法消融](figures/matched-river-ablation-20261211.svg)

差距是否来自更新顺序？先比较同步与交替，再把 CFR+ 的截断和平均视为组合改动。轮数为对数轴；结果不用于给大树算法排名。 [原始数据](results/matched-river-ablation-20261211.csv).

</details>

<details>
<summary>宽转牌：每轮收敛</summary>

![宽转牌：每轮收敛](figures/wide-turn-convergence.svg)

固定轮数时策略到了什么精度？只比较采样点；到达同精度用了多久，要看前面的时间图。 [原始数据](results/wide-turn-training.csv).

</details>

<details>
<summary>只更新当前座位：遍历消融</summary>

![只更新当前座位：遍历消融](figures/wide-turn-focus.svg)

能否省掉非当前更新座位的工作，又不改变 DCFR 策略？耗时须和相同的快照哈希一起读；每条路径一次观测不是稳定的产品倍率。 [原始数据](results/wide-turn-summary.json).

</details>

<details>
<summary>宽转牌存档大小</summary>

![宽转牌存档大小](figures/wide-turn-artifact.zh-CN.svg)

遍历更快会不会也省存档？两条 DCFR 路径的 TSV 一样大；CFR+ 无产物，不能算成成功求解的零字节。 [原始数据](results/wide-turn-summary.json).

</details>

<details>
<summary>六节点河牌进程内存</summary>

![六节点河牌进程内存](figures/matched-river-memory-20261211.svg)

内存配置更低，实测也更低吗？0.2 cbb 下各取七次数据，分别记录峰值工作集和提交内存，不含宿主及查询进程。 [原始数据](results/matched-river-memory-20261211.json).

</details>

<details>
<summary>历史产品路径的存档与查询</summary>

![历史产品路径的存档与查询](figures/legacy-product-paired.svg)

内存里求出来的结果能否存下并读回？两条路径都是 Riverline 的历史封装；保留存档失败，不给缺失结果编造首查时间。 [原始数据](results/legacy-product-paired.jsonl).

</details>

<details>
<summary>历史 CUDA 受限树更新法对照</summary>

![历史 CUDA 受限树更新法对照](figures/restricted-cuda-ablation.svg)

旧版受限河牌／转牌的耗时差异是轮数、每轮更新还是传输造成的？原表分列记录；这不是当前自研 CUDA，也不是不受限的三街求解。 [原始数据](results/restricted-cuda-ablation.csv).

</details>

<a id="如何复现"></a>

## 复现与进一步阅读

从仓库根目录运行 `python -B benchmarks/verify.py`，可用 Python 标准库复算小用例。它验证的是正确性，不是性能。见[用例清单](cases.json)、[独立验算](../tests/oracle/)和[复现实验边界](PROTOCOL.md)。

| 要进一步核对什么 | 入口 |
|---|---|
| 到达权重、阻断和加注规则是否一致？ | [自研河牌脚本](new_river_pilot.py) · [对照组脚本](legacy_river_pilot.py) |
| 问题是树太大，还是运行预算不允许？ | [3-bet 尺度](hu_3bet_multisize_example.mjs) · [理论预设](hu_3bet_theory_preset.mjs) · [预设测试](hu_3bet_theory_preset.test.mjs) · [两尺度一次加注](hu_3bet_two_size_one_raise.mjs) · [宽河牌](hu_3bet_wide_river_proof.mjs) · [翻牌容量](hu_3bet_full_flop_capacity.mjs) · [保护矩阵](solver_protection_matrix.mjs) |
| 如何区分结构预检、计算成功与产品存档成功？ | [CPU 基线](cpu_practical_full_flop_baseline.mjs) · [stdin 容量](flop_capacity_stdin.mjs) · [形状校验](flop_shape_check.py) · [中型翻牌](flop_medium_review.mjs) · [翻牌产品验收](flop_product_accept.mts) · [历史产品路径](flop-product-paths.json) |
| 产品能否提交、读出并重开同一份转牌研究？ | [切换用例](turn-cutover-cases.json) · [矩阵测试](test_turn_cutover_matrix.mjs) · [作业探针](turn_job_probe.mjs)（[测试](test_turn_job_probe.mjs)）· [研究探针](turn_study_probe.mjs)（[测试](test_turn_study_probe.mjs)）· [产品验收](turn_product_accept.cjs) · [接入桥](turn_product_bridge.py) |
| 如何复跑河牌进程测量和独立 GPU 微基准？ | [河牌内存脚本](matched_river_memory.py) · [河牌时延脚本](matched_river_pilot.py) · [CUDA 冒烟测试](hu_3bet_cuda_terminal_smoke.py) · [批处理内核](hu_3bet_terminal_batch.ptx) · [CUDA 实验说明](../cuda/README.md) |

[绘图脚本](generate_figures.py) · [验算配对绘图](generate_audit_pairs_figure.py) · [历史实验](RESEARCH-RESULTS.md) · [CPU 工程复盘](ENGINEERING-LESSONS.zh-CN.md)。归档二进制和私有范围权重不随仓库提供；可以独立查阅公开原始结果和图表，但拿不到原输入的实验不能原样复跑。

[CPU 转牌实验](../src/cpu/TURN.md) · [算法定义](../docs/research/ALGORITHMS.md)
