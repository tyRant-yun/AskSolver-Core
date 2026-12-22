# FLOP-PAIR-02 · 从翻牌求解到研究档首查

两组局面里，Riverline CPU 比 GPU 更快到达首查，postflop-solver (PFS) 的总时间最短。Riverline CPU 训练较快，冻结、编码和写入研究档的时间抵消了这项优势。GPU 占用的 CPU 核心最少。这里的树只有 318,852 个节点，不能据此判断千万节点的排序。

[输入生成器](fixture.py) · [实测摘要](results.json) · [CPU 保存协议](../../src/cpu/STUDY.md) · [GPU 保存协议](../../cuda/worker/PROTOCOL.md)

## 等到可研究需要多久

单位为秒。全档计时始于作业派发，包含进程启动、建树、求解、保存和新进程重开首查。首查读取根节点前 100 手的策略。排除编译、输入准备、CPU 适配器预绑定、独立复算和桌面界面。各阶段按引擎事件取值，未列初始化、调度、进程退出等开销。每个格子仅一次测量。

| 局面 | 引擎 | 轮数 | 训练 | 收敛检查 | 保存 | 重开首查 | 总计 | 存档 FP64 精度 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SRP | Riverline CPU | 140 | 6.570 | 0.987 | 2.749 | 0.183 | **11.162** | 0.471943% |
| SRP | Riverline GPU | 150 | 7.598 | 1.903 | 1.463 | 0.193 | **13.705** | 0.448555% |
| SRP | PFS | 120 | 8.055 | 0.641 | 0.307 | 0.472 | **9.641** | 0.433871% |
| 3bet | Riverline CPU | 90 | 1.095 | 0.161 | 0.661 | 0.183 | **2.401** | 0.421474% |
| 3bet | Riverline GPU | 90 | 3.446 | 1.045 | 0.698 | 0.203 | **7.013** | 0.446165% |
| 3bet | PFS | 80 | 1.473 | 0.102 | 0.144 | 0.132 | **1.885** | 0.496981% |

CPU 训练扣除原生 train_s 中已包含的 checks_s，保存包括冻结和后端保存阶段。GPU 训练和检查取 CUDA 记录，保存为直写耗时，含物理还原和报告求值。PFS 保存含 finalize、压缩、写入和 sync_all。三者的可读取内容和文件组织不同。CPU 与 GPU 都保存 S3 Full，GPU 使用更快的河牌压缩设置。PFS 使用其原生压缩存档。

### TexasSolver 单独计时

同一台机器运行原版 console。两席组合和权重逐手一致，独立遍历其构造树，核对每条下注线的金额、可选行动、底池、两街剩余发牌数和节点总数。原生 5000% 河牌加注均被封顶到剩余筹码，不额外加入全下开注。行动按语义匹配，两边的座位编号和动作排列不同。

| 局面 | 轮数 | 原生报告精度 | 启动至末次精度输出 | 启动至翻牌 JSON 导出及退出 | 翻牌 JSON |
|---|---:|---:|---:|---:|---:|
| SRP | 101 | 0.461656% | 29.264 s | 29.533 s | 115,244 B |
| 3bet | 81 | 0.433519% | 10.088 s | 10.272 s | 23,944 B |

console 以两席最佳回应之和的一半除初始底池报告百分比。初始检查后第 11、21、31…轮检查。其 JSON 导出需在内存中构造输出树，本轮只导出翻牌并检查根策略字段。未测三街完整导出、重开和独立精度，不参与全档排名。其自报训练时钟不含启动和末次最佳回应，表中统一采用外部墙钟。

## 资源

单位为 MiB。工作集为约每 40 ms 采样的 Windows Job 内各进程之和的峰值，可能漏掉瞬时峰值。CPU 核数为作业 CPU 秒除以作业墙钟，不含重开。显存为 WDDM 进程本地采样峰值，两个 GPU 作业都未观察到非本地增长。GPU 利用率取 NVML 全卡作业期平均，可能包含其他活动。逻辑读写为 Job 计数，包含首查，缓存命中也计入。卷级数据包含系统后台及延迟写回，只作参考。Texas 的写入量只对应翻牌导出及运行日志。

| 局面 | 引擎 | 平均 CPU 核数 | 工作集 | 显存 | GPU 利用率 | 逻辑读 | 逻辑写 | 卷读 / 写 | 全档 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SRP | Riverline CPU | 16.97 | 458.6 | — | — | 653.8 | 872.7 | 0.00 / 753.31 | 232.29 |
| SRP | Riverline GPU | 1.30 | 520.0 | 572.8 | 70.3% | 21.2 | 322.4 | 0.04 / 440.33 | 322.41 |
| SRP | PFS | 23.88 | 576.5 | — | — | 84.8 | 84.8 | 0.00 / 85.42 | 84.79 |
| SRP | TexasSolver | 16.40 | 1331.3 | — | — | 52.0 | 0.19 | 0.00 / 1.10 | — |
| 3bet | Riverline CPU | 10.79 | 131.9 | — | — | 147.6 | 197.7 | 0.00 / 64.03 | 63.46 |
| 3bet | Riverline GPU | 1.03 | 283.0 | 226.8 | 66.1% | 21.1 | 82.8 | 0.98 / 83.16 | 82.83 |
| 3bet | PFS | 21.39 | 188.2 | — | — | 16.0 | 16.0 | 0.00 / 16.82 | 15.98 |
| 3bet | TexasSolver | 12.46 | 394.1 | — | — | 52.0 | 0.10 | 0.00 / 0.18 | — |

## 改动前后

对照为合并 #38 后 d5ca0b1 的 FLOP-PAIR-01。每个引擎和自身对照的轮数、独立 FP64 EV 与双方最佳回应一致。两次测量之间有负载与频率波动，不能从单次小幅墙钟变化推断稳定加速。未复测千万节点。

| 引擎与局面 | 保存秒 | 总秒 | 逻辑读 MiB |
|---|---:|---:|---:|
| CPU SRP | 71.994 → 2.749 | 80.643 → 11.162 | 4320.3 → 653.8 |
| CPU 3bet | 13.871 → 0.661 | 15.651 → 2.401 | 945.8 → 147.6 |
| GPU SRP | 1.680 → 1.463 | 13.781 → 13.705 | 343.8 → 21.2 |
| GPU 3bet | 1.009 → 0.698 | 7.289 → 7.013 | 104.1 → 21.1 |

- 现存 CPU 验收记录中 9 份成功回执只覆盖 5 份不同策略。未找到发布前重放拦下真实失误的记录。CPU 默认省去额外物理复算和保存后重放，同时以最多 8 线程流水写入翻牌 Full。两项改动合计产生上述收益。默认的训练分数不能替代存档精度，特别是量化模式。
- 在 GPU 阶段记录中检索实际的 S3 损坏、摘要或物理质量报错，未见发布前整档扫描拦下真实异常。先前三次同一千万节点直写各用 4.28–4.52 秒复读，GPU 与物理 FP64 最大差约 1.01e-7 bb。成功样本存在选择偏差，不能推出总体检出率。默认去掉直写后全档扫描。普通 RLP 改在写入时校验策略值域。GPU 物理求值与生成显示值共用遍历，保留 0.0002 bb 的 GPU 一致性门槛和目标精度校验。
- 两端保留读档校验、配额、取消与原子发布。未预先扫描的受损块可能在访问时才暴露。CPU plan 和 run 或 GPU solve 加 `--audit` 恢复额外检查。CPU 需重新 seal。离线验收仍完整检查存档。PFS 的文件更小，Riverline CPU 的冻结文件仍占用大量 I/O，值得进一步优化。

## 复现条件

Windows x64，i7-14700HX，28 逻辑线程，16 GB，RTX 4060 Laptop 8 GB，Python 3.14.3。串行次序为 TexasSolver 3bet、SRP，随后 SRP GPU、CPU、PFS，再 3bet PFS、CPU、GPU。合成范围，零抽水，Jd Td 9h。SRP 底池 6 bb、后手 97 bb，570 × 657 手牌。3bet 底池 16 bb、后手 92 bb，114 × 143 手牌。双方三街下注分别为 25%、50%、75%，只允许河牌全下加注。100 cbb = 1 bb。最多 400 轮，目标 half NashConv ≤ 0.5% 底池，除 Texas 外每 10 轮检查。算法、每轮工作量、实际最后精度均有差别。

由下列命令生成对应输入。换用 3bet 时将 srp 改成 3bet，CPU 目标改为 8 cbb。用各自新目录和输出名，在支持原生库的 PowerShell 7.4+ 环境执行。CPU frame 需用原始字节传给标准输入。计时前构建依赖并准备好 manifest。

```powershell
python -B benchmarks/flop_save/fixture.py srp gpu > input.json
python -B benchmarks/flop_save/fixture.py srp cpu > cpu.frame
python -B benchmarks/flop_save/fixture.py srp texas > commands.txt
python -B benchmarks/flop_save/fixture.py srp pfs
$checks = (1..39 | ForEach-Object { $_ * 10 }) -join ','
python -B cuda/worker/worker.py solve input.json gpu.rls --dcfr --turn-iso --e6m9 --g6 --fused-reach --fast-export --river-iso --frontier-batches --hand-iso --direct-full --rounds 400 --target-half-pct 0.5 --timeout 215 --checkpoints $checks
$seal = python -B -m study.candidate seal $exe manifest --request-id seal | ConvertFrom-Json
python -B -c "import sys,subprocess,pathlib; subprocess.run(sys.argv[1:], input=pathlib.Path('cpu.frame').read_bytes(), check=True)" python -B -m study.candidate run $exe manifest --request-id trial --pin $seal.pin --bits 16 --threads 28 --rounds 400 --target 3 --interval 10 --mode full --time-ms 200000 --output cpu.rls
& $console -i commands.txt -r $resources -m holdem
```

- [TexasSolver console](https://github.com/bupticybee/TexasSolver/tree/02c8021ee1307c18aa1e76b772c6ae1451601bc6) 使用本机现有 GCC OpenMP 构建，28 线程，花色同构。检查工具只读命令到 start_solve 前。
- [postflop-solver](https://github.com/b-inary/postflop-solver/tree/9d1509fe5077d019825f833eed04b16d342dfda1) 0.1.0，默认功能加 zstd，release、thin LTO、codegen-units=1、target-cpu=native、Rayon 28 线程。Flop 开始，三街 BetSizeOptions 的 raise 参数分别为空、空、a，donk 取 None，自动全下与合并阈值均为 0。allocate_memory(true)，solve_step 从 0 开始，每十轮 compute_exploitability × 100 / pot。finalize 后 save_data_to_file 使用 Some(1)，刷盘后由新进程 load_data_from_file 和 strategy。
- 比较 CPU 和 GPU 树中每个节点的类型、座位、牌序、金额、边和子节点。计时外对 S3 执行 verify，解码全部 2402 个块。PFS 用 apply_history 逐项核对 127600 个决策点的路径、行动席与行动金额并重排手牌。对 49 × 48 种转河牌顺序，按阻断和兼容组合质量用 [Replay](../../study/replay.py) 分别计算 EV 与逐手最佳回应。按 (双方 BR 之和 − 双方 EV 之和) / (2 × 底池) 核验实际策略。所有完整存档均达标。
