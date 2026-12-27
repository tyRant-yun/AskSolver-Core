# Historical evidence / 历史证据

[Current W4 benchmark / 现行 W4 基准](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) · [Benchmark atlas](README.md) · [中文图集](README.zh-CN.md)

## CUDA history / CUDA 沿革

| Record / 记录 | Evidence boundary / 证据边界 |
| --- | --- |
| [River primitives](../docs/research/cuda-river-experiments.md) | Independent terminal and one-step checks. / 独立终局和单步检查。 |
| [December 12 restricted three-street tree](GPU-WIDE-THREE-STREET-20261212.md) · [中文](GPU-WIDE-THREE-STREET-20261212.zh-CN.md) | Forced first check for OOP on every street. / 每街 OOP 首次强制过牌。 |
| [Capacity and jam correction](GPU-CAPACITY-LEDGER-20261212.md) · [中文](GPU-CAPACITY-LEDGER-20261212.zh-CN.md) | Corrected legal menus, estimates and one measured board. / 校正合法菜单、估算及单牌面实测。 |
| [December 13 expansion](GPU-EXPANSION-STAGE-20261213.md) · [中文](GPU-EXPANSION-STAGE-20261213.zh-CN.md) | Conditional subtree and expanded-tree runs with different timing boundaries. / 条件子树和扩展树试跑，计时口径不同。 |
| [Device-resident two-size baseline](resident_two/README.en.md) · [中文](resident_two/README.md) | Historical 2.35M-node three-street result with 8.775 GiB measured peak. / 历史 235 万节点三街记录，峰值 8.775 GiB。 |
| [Host spill proposal](https://github.com/tyRant-yun/riverline-solver/blob/32e5b2186b122906cb5d4c12aca0b2f5a6b8318c/benchmarks/GPU-HOST-SPILL-DESIGN.zh-CN.md) · [GPU execution proposal](https://github.com/tyRant-yun/riverline-solver/blob/6641b6186a31a0c5e12037615836cd4935eb2230/docs/research/GPU-FIRST-EXECUTION.md) | See the host-spill design record below. / 主内存分批设计见下文。 |

### Host spill design / 主内存分批设计

Can the historical 2,180,472-node SPR game fit a 10 GiB solver budget? The all-resident FP32 estimate was 14.230 GiB. The proposed control kept the regrets on-device and compared the same tree, precision, update order and frozen-policy audit with a turn-partitioned average-strategy bank in host memory. The pinned-buffer copy-only control measured 17.66–23.27 GiB/s. That implies 0.58–0.76 s of unoverlapped copies per two-seat round for the average-strategy bank. It excludes pageable-to-pinned copies, kernel work and scheduling.

The repository adopted no host-spill mode from this proposal. The exact historical experiment is currently not reproducible because there is no end-to-end implementation or full public input. Inspect the estimate and falsification criteria with `git show 32e5b2186b122906cb5d4c12aca0b2f5a6b8318c:benchmarks/GPU-HOST-SPILL-DESIGN.zh-CN.md`. The [public two-round resident fixture](../README.md#windows-cuda-solve-and-query) exercises the supported CUDA path.

历史受限树按 2,180,472 节点、10 GiB 求解预算估算，全驻留 FP32 需 14.230 GiB。提案拟固定同树、精度、更新顺序和策略复验，将遗憾值留在显存，把均策按转牌分批换入换出。锁页控制组测得 17.66–23.27 GiB/s，对应双座轮约 0.58–0.76 秒的无重叠复制，不含普通内存转存、内核或调度。原方案未实装，完整公开输入缺失，原试验当前不可复现。

## Early CPU and product-path evidence / 早期自研内核与产品试验

> 历史参考记录。旧 CPU/产品构建基于 `b-inary/postflop-solver@9d1509f`，不是上游原版跑分。旧线衍生 CUDA 单独归类。见[对照组身份](BASELINES.md)与[现行图集](README.zh-CN.md)。

## 问题与范围

这批早期试验先验证自研内核能否训练、保存并接受独立验算，再检查能否接替当时的旧产品路径。下表分开列出不同实现、实验设置和结论边界；它不是现行产品功能清单，也不是跨实现的统一计时对照。

## 结果按实现身份分开

| 实现 | 真实覆盖与结果 | 不能推出 |
| --- | --- | --- |
| 自研 CPU | 有界 HU 河牌可从空策略迭代，导出后重开并用独立枚举核对；转牌至河牌的固定策略 EV 与最佳响应通过边界测试。 | 不等于多尺度完整翻牌求解，也不等于桌面功能回归通过。 |
| 自研 CUDA | RTX 4060 Laptop，8 GiB（驱动报 8,188 MiB）；六节点半池河牌一轮更新，三个 fixture 共 63 项。 | 不是通用 GPU 全树吞吐或提速。 |
| 旧线 CPU/DCFR 参考 | 8h7d2c，730/1,004 个正权重组合，根池 5bb、剩余有效 97.5bb；翻牌 OOP check、IP 33%、允许 OOP 一次 2.5x 加注；转牌 50%、河牌 75%、无后续加注。完整后续发牌，但每街/位置只有一个主要开注尺度。8 线程研究探针，120 轮 / 23.80 秒首次采样过 0.1% 根池，490 轮 / 101.53 秒保存 0.01% 结果。 | 不是自研内核测量；并非通用多尺度树；包括求解与审计的探针不可直接和应用端重开比速。 |
| 旧线产品流程 A/B | 同一 8h7d2c 树、范围、质量与原生重开：旧版一次 112.04 秒，一次超时；审查候选两次 109.41、120.26 秒。相同 120 轮及成功回执质量 0.477291 cbb。 | 不能宣称稳定提速；审查候选仍非独立内核。 |
| CUDA 算法试验（旧线衍生） | 同卡、受限 river/turn，无通用翻牌或任意加注；三次新进程配对，每种 range 内同一合法树。三组范围的 DCFR 均比 CFR+ 少轮数到 0.1%。 | 非独立 CUDA 全树结果；传输字段是 API payload，不是物理带宽。 |

原始材料：[旧线收敛曲线数据](results/legacy-flop-convergence.csv)、[逐轮更新时间](results/legacy-flop-update-times.csv)、[受限 CUDA 汇总](results/restricted-cuda-ablation.csv)、[旧线产品 A/B 回执](results/legacy-product-paired.jsonl)。精度列采用 half NashConv / 初始底池；0.1% = 0.001。收敛只在实际审计时记录；逐轮更新时长不含建树、保存或重开。CPU 型号未随该探针锁定，保留未知，不用其他设备型号替补。原始材料不含私有范围数据和原生大档案；因此这份记录不能单独重建历史 8h7d2c 输入。自研可复现的合成输入见 [cases.json](cases.json)。

## 河牌复算与产品接入试验

- **早期河牌复算（2026-12-10，Win64）**：自研 CPU 在 2 bb 半池合成用例训练 2,200 轮，存档重开后通过 32 项独立核对，最大误差 1.88410935201034e-14。半 NashConv 为 0.49152606 cbb，约为根底池的 0.246%，未达 0.1%。
- **功能通过（两棵合成河牌树）**：半池树 6 节点，独立复核 32 项，13,090 轮到 0.19906191 cbb；带阻断、双边多尺度及加注的非对称树 45 节点，332 项独立复核，100,600 轮到 0.19875576 cbb；10 万轮上限时未达标，且未打印成功快照。两份输出均从盘重读。2bb 根池的这条阈值为 0.2 cbb（half NashConv / pot = 0.1%）。
- **产品数据合同通过（上述覆盖）**：本机试验桥读取真实 TSV，按显式路径传播组合权重，按合法私牌对推导相容质量、权益和 EV。与真实快照报告的行动 EV 和到达质量交叉核对后，走产品现有分页函数、schema 和投影。两张树双席 102 页、198 行全过。不可达行不会在产品投影暴露为真实 EV。此轮未验证应用启动作业、写档与实际产品重开、完整转牌/翻牌等能力。
- **全范围河牌已运行、未过生产门**：两个预注册河牌，每席 1,081 组合、87 个节点、30 个决策、根节点 Check/Bet100/Bet200；各跑 10 轮，内核自报 71.75223921、73.44293404 cbb。仅作能力和收敛诊断，未达 0.2 cbb，未外部审计全树快照，也未作同树旧线计速。注册转牌/翻牌四例缺生产求解能力；不要算入性能分母。
- **旧核心诊断对照**：同一半池小树旧核心 200 轮，重开后独立结果 0.17888546 cbb。但两套重开覆盖和计时路径不同，轮数只作为收敛诊断，不换算成速度倍数。
- **GPU**：RTX 4060 Laptop（8,188 MiB）通过固定河牌一步 63 项及 1,081 行迭代更新原语；不能持续求解通用树或交付产品数据，完整 GPU 功能不通过。

后续公开宽转牌、内存与 GPU 试验按更新后的测量口径收录于[研究索引](../docs/research/README.md)与[工程复盘](ENGINEERING-LESSONS.zh-CN.md)，不替换这份历史证据。

这批历史试验验证了快照格式可读和小树数值一致性。完整替换仍要单独验证真实宽树达标、产品端到端流程与发布来源，见[求解验收](../docs/research/acceptance.md)和[同树对照协议](HEAD-TO-HEAD.md)。
