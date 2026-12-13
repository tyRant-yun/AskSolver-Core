# 真实训练的单变量试验

[实测基线](README.md) · [依赖和复跑](REPRODUCE.md) · [训练入口](climb.py)

河牌平均策略表的 binary16 存储已列为 CUDA 研究训练选项 `river16`。后悔值、累加和策略归一化保留 FP32。每次写回河牌平均表都发生舍入。FP32 仍是精度参照。当前只覆盖 8♥7♦2♣、20 bb 底池、90 bb 后手、671 × 451 手、256 轮。本入口不改产品、原生解或旧实验配置。

## 如何逐步采纳

1. 固定已验的基线、输入、设备、规则和轮数。先声明优化目标，每次只改一个因素。当前目标是降低训练进程的本地显存峰值。
2. 每次独立建树，从翻牌根训练至河牌。实时显存准入失败就停，不切换精度、不减少动作、不迁移到主存。对照组无法准入时可以独立试跑半宽，但结果仅记为 `unpaired`。
3. 同树 FP32 与半宽都须通过 CPU FP64 复算和常驻核对。比较根 EV、最佳响应、逐手与低频误差、尾部、显存、训练和端到端耗时。只在峰值确实下降且下述检查通过时记录 `memory_gain_on_this_tree`。失败保留证据并继续使用旧基线。不自动改写默认值。
4. 跨牌面推广前另做留出板。速度优化需要重复配对、交换先后顺序，避免把温度或缓存变化当成改进。菜单优化另用共同裁判单席重解，收益与误差分不开时保持原基线。单变量改进停滞后，另开实验验证相互影响的参数。

## 当前判据

沿用研究线，半 NashConv ≤ 0.5%，GPU 对独立 CPU 的根值和最佳响应最大差 < 0.0002 bb。沿用同树对照的绝对 EV 差 < 0.0001 bb、半 NashConv 差 < 0.001 个百分点、低于 1% 的动作频率偏差 < 0.1 个百分点。所有原有正频率动作不得归零。

新增两条**暂定的研究警戒线**。最大动作偏差不超过 2 个百分点，超过 1 个百分点的有效动作槽比例不超过百万分之一。它们依据已知 33/120 样本设置，用于防止下轮退化，仍需用新样本检验。这里按槽计数，不能据此保证高到达节点安全。频率尾部、逐手误差和策略损失需分别报告。

## 命令

从 Solver 工作树根目录执行。下面三条命令只做离线检查。

```powershell
python -B benchmarks/resident_two/climb.py plan --menu split
python -B benchmarks/resident_two/climb.py review --menu 33-120
python -B benchmarks/resident_two/test_climb.py
```

`plan` 采用 10.5 GiB 假定空闲量，列出字节估算。首次验证 33/120 的历史结果显示进程峰值节省 2.094 GiB，760 个动作槽偏差超过 1 个百分点。下一棵 `split` 固定河牌 BB 33/75、SB 75/100，预计含余量需要 FP32 8.833 GiB、半宽 6.830 GiB。该树的半宽峰值与策略误差尚未实测。

下列示例会消耗新的单卡预算，400 秒只作示例。使用已批准的额度和新目录名。预算含两次工作进程的建树、训练、读回和 CPU 验算，独立的 CPU 牌力准备和编译另计。串行执行，达到限时即停。

```powershell
python -B benchmarks/resident_two/climb.py trial --menu split --mode pair --name split-storage-01 --seconds 400
python -B benchmarks/resident_two/climb.py review --menu split --report target/split-storage-01/report
```

`pair` 顺序生成 FP32 参照和半宽候选。只做一次真实训练时可显式选 `--mode river16` 或 `--mode fp32`。菜单还支持 `33-75`、`33-100`、`33-120` 和 `union`。查看本机 `target/<name>/trial.json`、`report/decision.json` 和各项 CSV。私有策略参照只保存在忽略目录中。
