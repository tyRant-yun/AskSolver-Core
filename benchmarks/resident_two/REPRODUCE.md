# 复跑、口径和边界

[本轮短报告](README.md) · [上轮引擎与依赖](../compact_menu/REPRODUCE.md) · [源文件固定摘要](../compact_menu/source.json) · [工作进程记录](results/jobs.csv) · [版本清单](results/versions.json)

## 环境

本机分支 `codex/gpu-reach-replay-1213`，基底 `757b2861d20826a859111a4fadf4dab9b83b5ee2`，本地跟踪的 Solver main 为 `deb63fffb7ca0d069ed2616457ac35b4e0b4e078`。Windows 11 x64、RTX 4070 SUPER、驱动 610.88、Python 3.13.14 标准库、UCRT64 g++ 16.2.0。仅研究脚本，没有修改 Rust、产品、原生解格式或依赖。CPU 验算单线程，C++20、`-O3 -ffp-contract=off`。CUDA Driver API 加载 PTX，不需要 nvcc。

本轮沿用前轮锁定的物理组合、各牌面牌力和 CUDA 程序。额外锁定的 `fo10-stream-04/group.ptx` SHA-256 在 [kernels.py](kernels.py)。原始输入和同树策略参考只在本机。脚本默认从 `%USERPROFILE%\Riverline-GPU-Astra-20261212` 读既有档案，输出只能使用本地忽略目录。未调用外部求解服务。

## 命令

在上述独立 Solver 工作树根目录执行。只验证随报告提供的聚合结果和结构时，无需显卡或私人范围。

```powershell
python -B benchmarks/resident_two/replay.py verify
```

已有本轮本机结果时，可离线重建表和图。输出必须指向尚不存在的目录。

```powershell
python -B benchmarks/resident_two/replay.py report --out target/resident-two-recheck
```

从头重跑需要一轮新的 GPU 预算，下方命令仅作复现说明。运行前确认已有本机输入、g++、NVML、Windows GPU Process Memory 计数器、可用磁盘和显存。使用新名字防止覆盖。

```powershell
python -B benchmarks/resident_two/replay.py run --name resident-two-repeat-01
```

[replay.py](replay.py) 重建牌力表和 CPU 验算器，在 `target/<name>` 下创建独立输出。按实际计时限制串行工作进程总时长，保留约两秒结束余量。首次已复用前轮 `target/compact-v1/rb` 和 `audit.dll`，牌力准备历史耗时 4.37 秒，未计入本轮每棵树。实际逐项执行的任务、限时、准入及失败见 jobs.csv。整合后的复跑入口没有另外消耗一次完整训练预算。首次宽裁判未分组，触发 CUDA 剩余量保护后退出。一个 8 轮预检因同名模块导入失败在迭代前停止。修正后另开目录，失败耗时也计入。复跑直接用修正版。首对 33/120 后加入宽树分组及逐手检查，后续补充 S 标签、观察器和汇总工具，各次文件摘要因此不同。

## 规则与常驻

- [rules.py](rules.py) 采用整数 0.01 bb。街初底池 P，双方最高承诺 H，跟平后底池 P + 2H。加到 H + round(0.60 × (P + 2H))，四舍五入到分，受最小加注和后手上限约束。第一次普通加注后不再生成普通加注。SPR 用跟平后的剩余筹码除以跟平后底池。合法 JAM 单列，封顶后同额合并，面对全下只可弃跟。过牌后对手仍可主动下注。
- [test_rules.py](test_rules.py) 用 Decimal 独立重新构造所有公共模板的合法动作，逐项查对弃牌收益、摊牌、发牌、重复节点、最小加注、短全下、SPR 边界和工作区索引。所有同一底池的不同历史仍各有独立策略。49 张物理转牌各有 48 张河牌，每对不冲突私牌有 45×44 个发牌结果。
- [bind.py](bind.py) 对固定摘要的上一轮调度程序做受检查的替换。[kernels.py](kernels.py) 按发牌去掉绝不合法的组合槽，保留根部 671×451。后悔值、策略归一化、策略乘加和遍历保持 FP32。只有指定的河牌平均表在读写时转换 binary16，每轮都会舍入。第 256 轮累计线性权重上界 32,896，脚本限制最多 320 轮，不能把这个存法直接外推到更长的训练。GPU 训练按双方交替 CFR+ 更新，先使用对手到达完成终局和回传，再用同一块工作区算自身到达，四个翻牌前缀保留。U/U 只将互不相交的翻牌后续临时数组分成三组，所有组每轮全部执行。指针与训练表全程驻留，不以主存补容量。
- 从建树前的 NVML 空闲量减 512 MiB，与 10 GiB 取小。显式预算含两张表、牌力、索引、描述符、映射、工作区，另计 384 MiB 运行时预留。运行时预留是估计，实际仍检查 CUDA 可用量、整卡增量和进程本地占用。预检不足直接返回，运行中剩余不超过 512 MiB、增量达到 10 GiB 或温度达到 83℃ 即停。[capacity.csv](results/capacity.csv) 以空闲 10.5 GiB 给出统一预算估算。实际每次空闲与缺口见 jobs.csv 和 [resources.csv](results/resources.csv)，字节列使用 B。
- 只通过 `cuMemAlloc_v2` 分配训练缓冲，不启用托管内存、分页方案或自动减枝。NVML 与 Windows PDH 约 50 ms 间隔采样，进程 Local Usage 必须覆盖全部显式分配，Non Local Usage 不得高于驱动初始化基线。WDDM 的采样无法排除采样间瞬时驱逐。整卡使用含桌面，不能拿它和进程 10 GiB 预算混用。主存列 worker_peak_ws 是进程峰值工作集，peak_commit 是 Windows 进程峰值提交计数，包含驱动有关提交，不等同于物理内存或换页流量。
- PCIe 只计程序显式拷贝负载。h2d 为初始化上传，d2h 为检查点计数器和诊断，d2h_total 含最终逐组读回平均策略。迭代内训练表搬运为零，不含图提交、驱动或协议字节。train_s 只计提交和同步，pre_s 含输入、布局、模块和图创建。eval_s 为最后一次 GPU 检查点，audit_s 为最终导出及独立 CPU 验算，worker_s 包含启动、所有检查点和释放。单次计时不代表稳定加速比。

## 判优与诊断

1. [decode.cpp](decode.cpp) 从发牌、组合掩码及公共树顺序重新解码，无需 GPU 偏移映射。CPU FP64 [递归](../compact_menu/judge.cpp) 重算终局、两席 EV 和最佳响应，使用相同输入、公共拓扑与牌力，独立于 GPU 归约。中心化 EV 以 bb 表示，双方和为零。半 NashConv 百分数等于两席 BR 之和除以 2，再除以 20 并乘 100。0.5% 沿用前轮研究检查线。
2. 在每个博弈内，BB 博弈价值界为 [−BR_SB, BR_BB]。限制 BB 时用 U/U 减受限解，限制 SB 时反向。点估计用策略 EV，区间交叉相减并取非负，另留 0.0000001 bb 数值余量。没有将树外金额映射到最近动作。界基于最佳响应，既不代表统计置信度，也未做严格浮点区间证明。区间含零时无法据此证明某个菜单优于另一个。
3. [lines.csv](results/lines.csv) 固定 Q♥。reach_pct_qh 的分母是给定 Q♥ 后翻牌入口的不撞牌联合质量，joint_pct 则用翻牌原入口联合质量和 45 张合法转牌。正权手数与权重和按席分列。条件 EV 是到达该线后的中心化价值，含已投入筹码。仅列 GPU 与 CPU 同时抽核的 13 条线，完整根评估含全部 15 条翻牌发牌线。[hands.csv](results/hands.csv) 对加入观察器后的树按本手权重乘相容对手质量统计逐手数值误差，不将该误差当成删尺度损失。
4. [errors.csv](results/errors.csv) 在相同轮次、相同历史与有效私牌上比较归一化平均策略。按 FP32 频率分箱，按动作槽计数，不按到达加权。误差为概率单位，乘 100 得百分点。99 分位给出上界，空箱无意义。对照策略逐组保存在本机忽略目录，仅供精度检查。
5. [opportunity.csv](results/opportunity.csv) 在 U/U 冻结策略下，对每个可首注的河牌节点和手牌分别取全部与受限合法动作的最大继续 EV 之差。后续按冻结平均策略继续。以本手与相容对手的实际联合到达加权，按翻牌线路汇总。root_bb 已计发牌和根到达，cond_bb 条件于该席有首注机会。尾部列按条件到达质量给出，大于 1 bb 的贡献另列。这里量的是单步机会成本，不能与重解的博弈价值差相加。JAM 归入独立列。
6. [sizes.csv](results/sizes.csv) 只覆盖新增的分席完整树。distinct_regular 是低于全下的不同首注金额数。先按街、位置和不同金额数分层，再计算过牌、小注、大注和全下各自的联合到达比例。两档可分时，对每个首注节点分别按小注和大注后的本手相容质量归一化，计算两组手牌分布的总变差距离，即各手概率差绝对值之和的一半。最后按节点联合到达加权。该统计反映策略分工，不证明两档相对一档有博弈价值增益。
