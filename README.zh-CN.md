<a name="riverline-solverhu-nlhe-翻后求解器"></a>

# Riverline Solver：单挑德州扑克翻后求解器


[历史 CUDA 全常驻基线](benchmarks/resident_two/README.md)：235 万节点完整三街全显存常驻，实测峰值 8.775 GiB；含精度取舍与证据边界。

[W1–W4 阶段研究](benchmarks/tts/STAGE.md)汇总等工作量内核实验与两张牌面的达标首查对照。

[English](README.md) · **简体中文**

[![设计与取舍](docs/assets/nav-design.zh-CN.svg)](docs/README.md#工程主线) [![基准图集](docs/assets/nav-benchmark.zh-CN.svg)](benchmarks/README.zh-CN.md) [![本地复现](docs/assets/nav-reproduce.zh-CN.svg)](#复现)

[设计与取舍](docs/README.md#工程主线) · [基准图集](benchmarks/README.zh-CN.md) · [本地复现](#复现)

## 研究问题

Riverline 研究单挑无限注德州扑克（HU NLHE）的翻后求解。给定公共牌、双方可能持有的手牌及其权重，以及允许的下注和加注，求解器需要为各个决策点计算策略。双方范围越宽，要维护的手牌状态越多；增加下注尺度还会扩大后续分支。能快速解出小树的实现，不一定能在实际内存预算内处理宽范围局面。

**在不缩减范围、不简化行动树、不放宽精度门槛的前提下，哪些实现选择能降低时间和内存成本？** 我们固定牌面、权重和实际合法行动，分别测训练、验算、写档和首次查询。每轮更快、先达到精度、先拿到可读策略，是三个不同的结论。

本仓库是独立 Rust 研究内核，不是桌面客户端。CPU 有河牌、转牌至河牌和受限三街路径；CUDA 实验已完整训练部分三街树，但不是通用生产 GPU 解算器。规模可数、质量达标、可重开查询也应分开报告。

## 实测结果

### 宽范围转牌：遍历方式是否影响求解成本？

转牌至河牌用例有 11,115 个公共节点、576 × 407 个加权实体组合、两档开注和一次加注。先比较更新规则，再把 DCFR 固定下来，只改变遍历返回的价值向量：由两席改为只保留当前更新席位。目标是少做当前更新不需要的计算；代价是这一结果只验证了这条遍历路径，不能外推到所有树。

![宽转牌训练时间与半 NashConv；虚线是根底池 0.1% 的门槛](benchmarks/figures/wide-turn-time-quality.zh-CN.svg)

图的横轴只算训练；半 NashConv 衡量双方偏离当前策略、改用最佳回应能获益多少。另一个计时口径中，两条 DCFR 路线均在 180 轮达标，候选 TSV 逐字节一致，原生进程从启动到退出的耗时由 **68.22 秒降至 47.38 秒**（各一路一次冷启动观察，不是稳定提速估计）。基于 Postflop Solver 的历史 Riverline 构建约 6.05 秒写出自己的原生档；该格式与自研候选不同，不作同口径首查倍率。

[实验条件与方法](docs/research/WIDE-TURN.md) · [原始曲线与汇总](benchmarks/README.zh-CN.md) · [历史对照身份](benchmarks/BASELINES.md)

## 设计与取舍

![从博弈输入到可查询策略：冻结游戏、训练、验算、存档与查询](docs/assets/pipeline.zh-CN.svg)

| 工程阶段 | 问题 |
| --- | --- |
| [1. 定义游戏](docs/README.md#工程主线) | 哪些范围、阻断、下注和收益约定必须锁定，才能比较两个实现？ |
| [2. 验证策略](docs/research/ALGORITHMS.md) | CFR、CFR+ 和 DCFR 改变了什么？为什么同轮数不能替代同精度？ |
| [3. CPU 热路径](benchmarks/ENGINEERING-LESSONS.zh-CN.md) | 时间花在终局、遍历还是审计？哪些优化没能跨用例复现？ |
| [4. 内存与可查询](docs/research/SRP-DEPTH-WIDTH-ACCEPTANCE.md) | 容量准入、实际峰值、完整存档分别验证了什么？ |
| [5. GPU](benchmarks/PERFORMANCE-GPU-ACCEPTANCE.md) | 设备批处理节省的时间，能否覆盖传输、启动和同步成本？ |

## 复现

下面是公开小样例的正确性检查和图表重绘检查，不运行历史宽树。Rust 1.85.1 与依赖先行安装和缓存，再使用离线模式。

```sh
cargo +1.85.1 test --offline --locked
export RIVERLINE_INDEPENDENT_SOURCE_COMMIT="$(git rev-parse HEAD)"
cargo +1.85.1 test --offline --locked --manifest-path src/cpu/Cargo.toml
python -B benchmarks/verify.py
python -B benchmarks/generate_figures.py --check
python -B benchmarks/generate_audit_pairs_figure.py --check
```

PowerShell 将第二行替换为 `$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = (git rev-parse HEAD)`。完整运行条件、未分发的输入和复跑范围见[基准图集](benchmarks/README.zh-CN.md)。

## 仓库结构

[工程导航与源码入口](docs/README.md) · [实验索引与机器可读目录](docs/research/README.md) · [来源与复用边界](docs/research/source-provenance.md) · [历史内核快照](https://github.com/tyRant-yun/riverline-solver/tree/eb4f40fb2e6e2343ba2e4d23f3dae454961c8717)

[翻前范围编辑器](tools/range-studio/README.md)可离线编辑加权范围，并导出给 CPU 河牌求解参考 CLI。
