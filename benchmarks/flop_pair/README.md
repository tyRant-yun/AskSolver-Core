# P1 · Discovering two flop bet sizes / 翻牌首注双金额发现

[研究报告](REPORT.zh-CN.md) · [方法与证明](METHODS.zh-CN.md) · [基线交接](HANDOFF.zh-CN.md) · [锁定方案](PLAN.zh-CN.md) · [补充分析](SUPPLEMENT.zh-CN.md)

P1 chooses two integer amounts at one information set family, the SB acting in position after a BB check. All probes and deep validations train both players afresh on all three streets. The common judge performs a read-only FP64 replay. The counters, curves and decisions are reproducible offline. Solving the measured games again requires the original private weighted ranges and a resident Windows CUDA worker.

研究限定为 HU 单次加注底池。SB 开到 2.5 bb，BB 跟注，翻牌底池 5 bb，剩余 27.5 bb，无抽水。30 bb 有效筹码是容量约束下的实验设定。保留 BB 领先下注和每条真实加注路径。只改变 BB 过牌后 SB 的两个首注额。所有后续命令在仓库根目录的 PowerShell 执行，每次使用新的输出目录。

## 先复核证据

使用 Python 3.11 以上与 NumPy。源文件及测量参数按字节固定，需保留 Git 中的 LF。以下复算无需 GPU 或私有范围。第一条命令核对 [本次全量文件清单](results-index.json)、主实验、图表和补充分析。追加 `--capacity` 可重新生成两张主牌的 30 bb 容量普查。`--headroom` 进一步重建 30、40、100 bb 三种起始深度在两张牌上的全域显存直方图。只检查新主机上限时可直接查表，无需重算。

```powershell
$p = 'benchmarks/flop_pair'
python -B "$p/review.py"
python -B "$p/verify_pair.py"
python -B "$p/tables.py" "$p/results/evidence" target/p1-review/tables
python -B "$p/charts.py" target/p1-review/tables target/p1-review/figures
python -B "$p/capacity.py" "$p/results/evidence" target/p1-review/capacity
python -B "$p/capacity.py" "$p/results/evidence" target/p1-review/planning --headroom
```

[校验器](verify_pair.py) 按清单复核文件摘要、常驻采样、停止条件、策略摘要、实际动作树、搜索决定、重训覆盖和最佳回应算术。离线表格只复核已记录数值的关系。独立复算逐手最佳回应需要原策略存档和 [FP64 评估器](../sizing/response.cpp)。容量普查只用物理列数和树规则，不是 GPU 实测。

## 单个牌面，自选或自动两档

按 [worker 说明](../../cuda/worker/README.md) 准备 Windows CUDA 环境、Python、NumPy、支持 C++20 的 g++。设置 `$env:RIVERLINE_HU_REFERENCE` 为原始 HU 文件路径，SHA-256 见 [settings-v1.json](settings-v1.json) 的 source。只读输入，提取 SB 开池及 BB 跟注两份实体权重。以下命令各自独立创建输出。

```powershell
$p = 'benchmarks/flop_pair'
$ref = $env:RIVERLINE_HU_REFERENCE
python -B benchmarks/sizing/compile.py
python -B "$p/test_pair.py"
python -B "$p/recommend.py" discover target/p1-auto --reference $ref --board 8h7d2c
python -B "$p/query.py" target/p1-auto/final --line x
```

`discover` 做 8 次 128 轮反馈试算，选一对，再从零求解 640 轮。读取 `menu.profile.json`、`shape.json`、`answer.json` 和 `final/policy.rlp`。单路工具不做对照和共同复验。遇到预检、常驻、时限、到达守恒或精度检查失败会报错。交付须以成功退出和完整报告为准。

[可编辑示例](results/tables/examples/8h7d2c-adaptive.profile.json) 使用仓库已有的 `hu-general-postflop/8` 结构。每街按 OOP、IP 顺序。仅修改 `streetMenus.flop[1].bet`。最小 20%、最大 150%，相距至少 12 个百分点，步长 0.2 个百分点，按金额升序，整数百分数去掉小数点。例 `25.4%,72.6%` 对应 127、363 cbb。百分数不会被暗中四舍五入。`raise` 是加注到对方面额的倍数，法定最小值、封顶及自动全下仍由引擎处理。

```powershell
$profileFile = "$p/results/tables/examples/8h7d2c-adaptive.profile.json"
python -B "$p/recommend.py" plan target/p1-plan --reference $ref --board 8h7d2c --profile $profileFile
python -B "$p/recommend.py" solve target/p1-manual --reference $ref --board 8h7d2c --profile $profileFile
python -B "$p/query.py" target/p1-manual/final --line x,127,c,Qh,x,x,Jc
```

`plan` 只建树、写本机私有输入和计算容量。它不启动 GPU，不提供常驻验收。`solve` 执行一份完整验证。查询路径用 x、c、f、jam、实际本街投入总额和公共牌，可加 `--hand AhAs` 查询一手牌。修改金额后相应修改查询路径。输出的合法边中 -2、-1、0 依次为弃牌、跟注、过牌。

也可用 `--spot my-spot.json` 替换 `--reference $ref --board 8h7d2c`。输入必须恰有 board、pot、stack、minBet、ranges 五项。board 为三张牌的字符串数组，pot、stack、minBet 在 P1 中分别固定为 500、2750、100 cbb。ranges 为两个已过滤公共牌的实体手牌映射，先 BB 后 SB，键如 `AhAd`，权重为 0 到 1 的数值。完整匹配及隐私责任由本机用户掌握。自备输入不计入本次 benchmark。

### 复核换机后的单牌输出

若按上面的命令完成开发牌自动寻价或自选其中一个入围菜单，可从同一仓库根执行下面的只读比较。两条命令各自独立。也适用于同样流程生成的 K 高面入围解。

```powershell
python -B "$p/repeat.py" target/p1-auto
python -B "$p/repeat.py" target/p1-manual
```

[repeat.py](repeat.py) 只在求解成功后读取本机作业与原 P1 证据。它依次重放本地提案与提名、复核本地准入和常驻轨迹，按字节比较实际输入，逐个比较策略分组摘要、GPU 检查点的两席 EV / 最佳回应及最终 FP64 结果。它重新读取最终策略全文，每份已释放的试算只能比对提交时的摘要。发现路径须匹配原八步反馈路线。直接求解须匹配本牌一份入围解。返回双方的 worker 构建指纹，允许独立编译后 DLL 指纹变化。不同设备、编译器或数值路径可能导致精确复核失败，这时保留第一处差异，不能将新结果冒充原数据。这里不交叉比较两台机器的用时，不影响求解和入围。

## 复跑完整研究

```powershell
$p = 'benchmarks/flop_pair'
$ref = $env:RIVERLINE_HU_REFERENCE
$run = 'target/p1-repeat'
$archives = Join-Path $HOME 'Riverline-P1-repeat/target/holdbacks'
python -B benchmarks/sizing/compile.py
python -B "$p/run.py" all $run $ref --archive $archives
python -B "$p/evidence.py" $run $ref target/p1-repeat-evidence
python -B "$p/verify_pair.py" target/p1-repeat-evidence
python -B "$p/tables.py" target/p1-repeat-evidence target/p1-repeat-tables
python -B "$p/interpret.py" $run target/p1-repeat-explain
python -B "$p/walk.py" $run target/p1-repeat-walk
python -B "$p/bounds.py" $run target/p1-repeat-bounds --archive $archives
python -B "$p/response_shift.py" $run target/p1-repeat-responses --archive $archives
```

三条路线按 [锁定参数](settings-v1.json) 串行运行。先开发牌，后留出牌。共同复验后，才对所有未入围的不同组合做独立审计。`--archive` 指向全新私有目录，将事后重训的策略经逐字节摘要核验后分流到另一块盘。省略时全部深算策略保存在作业目录。建议留出约 20 GiB 工作盘及 50 GiB 归档空间，实际随牌面和树形变化。试算仅保留分组摘要、曲线、日志及审计。全部原始输入和存档均留本机。

本次实际分段启动的等价命令如下。不得和上面的 `all` 使用同一目录运行。开发牌三组已运行完毕时，`joint` 从存档启动共同复验。审计允许按已完成作业边界续跑，遇到半成品会停止。

```powershell
$run = 'target/p1-staged'
$archives = Join-Path $HOME 'Riverline-P1-staged/target/holdbacks'
python -B "$p/measure.py" launch $run $ref 8h7d2c
python -B "$p/run.py" joint $run $ref --board 8h7d2c
python -B "$p/run.py" run $run $ref --board Ks9s4h
python -B "$p/run.py" audit $run $ref --archive $archives
python -B "$p/query.py" "$run/8h7d2c/locked/final" --line x,117,c,Qh,x,x,Jc
```

若要核对 worker 修复，在完整 Git 历史下另执行 `python -B benchmarks/flop_pair/calibration.py target/p1-calibration $ref`。它会从锁定的远端提交导出旧 worker 到全新目录，复跑同输入、同 256 轮校准。计分阶段一律只用修正后的 worker。导出证据时可附加 `--pilot target/p1-calibration`。旧构建的另两次诊断只保留历史曲线，不计入正式比较。

## 共同 BB 的来源顺序

主实验完成后可单独执行下方命令。它只读已保存的六份入围策略，不启动 GPU，逐一核查两个牌面各六种来源顺序。按前序及每档归属去重后实际重放七种 BB，约用四分钟。[敏感性表](results/donors/comparison.csv)保留未去重的顺序数与重新计算的各组指标。

```powershell
python -B "$p/sensitivity.py" $run $ref target/p1-donors --main target/p1-repeat-evidence
```

## P1-T 的独立复现

[预先登记的移植问题](TRANSFER.zh-CN.md)把开发牌反馈组选出的两个金额原样带到新牌面，双方策略都从零训练。主实验及其错筛审计完成后单独运行。K♠9♠4♥ 复用相同的固定和反馈策略，Q♠J♥T♦ 为独立补充用例。已有主实验若放在其他路径，把以下 `$run`、`$archives` 和第一个证据目录替换为对应的实测位置。原机未达到 P1-T 全量补算的剩余时间条件。以下复现原样覆盖率。若要追加独立的 Q 高面错筛审计，在下方导出前另运行 `python -B "$p/transfer.py" audit $run target/p1-t $ref`，用单独的结果目录记录扩大的覆盖率。

```powershell
python -B "$p/transfer.py" run $run target/p1-t $ref --archive $archives
python -B "$p/transfer_evidence.py" target/p1-repeat-evidence target/p1-t-evidence target/p1-t-tables --export $run target/p1-t $ref
```

开发牌在新机器上如果选出不同金额，P1-T 会拒绝混用，须保留全新的独立试验记录。每台机器先核对容量、文件空间和时限。P1-T 另留约 25 GiB 磁盘。原始训练数据与范围不随公开证据分发。标有 `gpu-out-of-memory` 的联合树只通过 FP64 分组读取已有策略来复核，禁止将其计为 GPU 训练成功。

## 缩短试算的诊断

[工程问题和时间边界](FAST.zh-CN.md)单列。主表中的 [shorter.csv](results/tables/shorter.csv) 用实际计时做前缀反事实估算，同时列出反馈和预排在 5 至 8 步的结果。预排还列出全部 8 步、每步缩至 64 或 96 轮的结果。复现整卡活动采样需在一份新的事后重训已经开始且尚未结束时，另开一个终端，运行 `python -B benchmarks/flop_pair/activity.py target/p1-repeat/8h7d2c/audit/102-386 target/p1-activity`。采样约 90 秒，本机如有其他 GPU 工作负载也会计入。历史样本见 [activity.csv](results/activity/activity.csv)。

可单独按 [fast-v1.json](fast-v1.json) 检查把每个试算从 128 轮改为 64 轮后的真实新轨迹。保持同样的最终验证。必须先有同一次 P1-T 的三份 Q 高面解和证据。

```powershell
python -B "$p/fast.py" run target/p1-short $ref --transfer target/p1-t
python -B "$p/fast_evidence.py" target/p1-t-evidence target/p1-short-evidence target/p1-short-tables --export target/p1-short target/p1-t $ref
```

## 单独检查六步提名

[六步方案](PREFIX.zh-CN.md)在 Q 高面运行前锁定。只读取前六次试算的分数选出一对。先重用同样的冷训练结果。缺少相同金额时，`--cold` 允许另做一次完整验证。它与从零跑八步的计时对照只作为估算。未运行 P1-S 时去掉 `--short target/p1-short`，跳过创建和复制 `$joined/fast` 子目录的两行。新证据目录只接收同一次复验产生的文件。

```powershell
$joined = 'target/p1-combined'
if (Test-Path -LiteralPath $joined) { throw 'use a fresh evidence directory' }
New-Item -ItemType Directory -Path "$joined/transfer" | Out-Null
New-Item -ItemType Directory -Path "$joined/fast" | Out-Null
Copy-Item -Recurse -LiteralPath target/p1-t-evidence -Destination "$joined/transfer/evidence"
Copy-Item -Recurse -LiteralPath target/p1-short-evidence -Destination "$joined/fast/evidence"
python -B "$p/prefix.py" plan target/p1-t --short target/p1-short
python -B "$p/prefix.py" run target/p1-t target/p1-six $ref --short target/p1-short --cold
python -B "$p/prefix.py" export target/p1-t target/p1-six $ref --short target/p1-short --results $joined
```

## 独立的设备诊断

[device_worker.py](device_worker.py) 在单独的子进程里启用 [CUDA 事件](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/timing.py)、[核活动](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/activity.cpp) 或 [DRAM 硬件采样](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/bandwidth.cpp)。三次都按 8♥7♦2♣ 的固定两档和 6,144 MiB 上限冷启动，保留原始输入摘要、完整常驻记录和全部 50 个策略分组摘要。诊断不参与路线计时和最终验收。可用下面的命令重跑，另留 8 GiB 工作空间。CUPTI 需要驱动允许相应计数器访问。缺少权限时该诊断会明确失败。

```powershell
python -B -m pip install --only-binary=:all: --no-compile --no-deps --target target/profile-tools nvidia-cuda-cupti-cu12==12.9.79
python -B -m pip install --only-binary=:all: --no-compile --no-deps --target target/profile-runtime nvidia-cuda-runtime-cu12==12.9.79
python -B -m pip install --only-binary=:all: --no-compile --no-deps --target target/profile-compiler nvidia-cuda-nvcc-cu12==12.9.86
python -B benchmarks/profiling/build_tools.py
python -B "$p/device_probe.py" run target/p1-device-repeat $ref
python -B "$p/device_probe.py" export target/p1-device-repeat target/p1-device-report --main target/p1-repeat-evidence
```

第一份求解只加事件与主机计时，64 轮的双方 EV、最佳回应须和主实验第一个固定菜单检查点完全一致。其余两份各 12 轮，要求策略摘要一致。CUPTI 核活动丢弃开头两轮，按时间区间并集统计繁忙时间。DRAM 采样由独立进程中的设备计数器每约 2 ms 记录整卡读写字节，丢弃边界两条，检查覆盖。首次使用进程内计数器被常驻检查拒绝，保留[失败回执](results/device/previous/rejected-receipt.json)和前一批单独探针。复跑只需新的隔离流程。`dram.csv.gz` 是求解进程常驻轨迹，`dram-counters.csv.gz` 是独立硬件计数。参考 [NVIDIA CUPTI](https://docs.nvidia.com/cupti/main/main.html)。短探针的时间包括插桩影响。不能按探针总时长推算正式单次成本。

## 等结果宽范围摊牌实验

[P1-W](WIDE.zh-CN.md) 使用当前主线的无抽水输入、原始 tile 和独立的 [wide.cu](wide.cu)。实验不改默认训练调度。先跑设备探针，再按方案的门槛决定是否做短测和完整复验。以下的 `$run` 指同一次 P1 重跑，`--main` 指从中生成的证据。工具默认用已收录的主实验，跨来源查验时须显式指定。

```powershell
python -B -m pip install --only-binary=:all: --no-compile --no-deps --target target/profile-nvrtc nvidia-cuda-nvrtc-cu12==12.9.86
python -B "$p/wide.py" build $ref
python -B "$p/wide.py" short target/p1-wide-repeat $ref $run
# 仅在短测的两份相邻对照均通过后运行
python -B "$p/wide.py" deep target/p1-wide-repeat $ref $run
python -B "$p/wide.py" export target/p1-wide-repeat target/p1-wide-report --main target/p1-repeat-evidence
```

短测与完整配对通过后可追加[融合版设备诊断](WIDE_PROBE.zh-CN.md)。使用上方六步说明中建立的 `$joined`，只加入新实测的主实验、设备探针和配对记录。另留 8 GiB。

```powershell
Copy-Item -Recurse -LiteralPath target/p1-repeat-evidence -Destination "$joined/evidence"
Copy-Item -Recurse -LiteralPath target/p1-device-report -Destination "$joined/device"
Copy-Item -Recurse -LiteralPath target/p1-wide-report -Destination "$joined/wide"
python -B "$p/wide_probe.py" run target/p1-wide-repeat/diagnostic $ref target/p1-wide-repeat
python -B "$p/wide_probe.py" export target/p1-wide-repeat/diagnostic "$joined/wide_device" --results $joined
```

## 数据地图

| 文件 | 核对内容 |
|---|---|
| [routes](results/tables/routes.csv) · [comparisons](results/tables/comparisons.csv) | 三路线的计费、树大小、峰值显存、两种 EV、受限均衡值上下界及差分 |
| [steps](results/tables/steps.csv) · [curves](results/tables/curves.csv) | 每次提案、实际整数金额、反馈预测、提名分、各检查点与深算复核 |
| [jobs](results/tables/jobs.csv) · [cost](results/tables/cost.csv) | 每个求解和各阶段计时、显存、训练标识及停止原因 |
| [audit](results/tables/audit.csv) · [misses](results/tables/misses.csv) · [posthoc](results/tables/posthoc.csv) · [decomposition](results/tables/decomposition.csv) | 全集深算、错筛及仅供诊断的其他检查点排序 |
| [新提案分组](results/tables/proposals.csv) | 两组各自后四对的平均值区间、相对固定组的逐对结果和试算成本 |
| [partners](results/tables/partners.csv) | 每对共用一个金额的已测组合，只换另一个金额，逐项核对受限均衡差值 |
| [horizons](results/tables/horizons.csv) · [audit_cutoffs](results/tables/audit_cutoffs.csv) | 终局轮数、保证收益、前缀复算和用最佳回应提前结束审计的诊断 |
| [common](results/tables/common.csv) · [openings](results/tables/openings.csv) | 共同 BB 的最佳回应、每档边际机会与实际频率 |
| [开发牌](results/explain/8h7d2c.json) · [留出牌](results/explain/Ks9s4h.json) | 各自重训后，手牌构成、BB 加注和跟注后的双方后验变化 |
| [开发牌回放](results/walk/8h7d2c.json) · [留出牌回放](results/walk/Ks9s4h.json) | 可按行动路径查询的三街例子，含真实发牌概率、跟注后底池和有效后手 |
| [开发牌](results/responses/8h7d2c.json) · [留出牌](results/responses/Ks9s4h.json) | 同一个金额换搭档时，逐手分解 BB 在该金额下的回应差异 |
| [容量](results/capacity/domain.json) · [深度](results/capacity/depth.csv) | 全部格点的容量推导与不同有效筹码的预排树普查 |
| [开发牌边界](results/bounds/8h7d2c.json) · [留出牌边界](results/bounds/Ks9s4h.json) | 只利用已出现的金额，列出全部一、二、三档的保守上界及每档的边际证据 |
| [跨牌面](results/transfer/tables/routes.csv) · [Q 高面轨迹](results/transfer/tables/steps.csv) · [有限覆盖](results/transfer/tables/misses.csv) | 只迁移金额与重新寻价的对照。第三张牌 P1-T 提名中 2 / 8 有完整解 |
| [短试算](results/fast/tables/routes.csv) · [实际路径](results/fast/tables/steps.csv) | 128 与 64 轮反馈的计时、完整重训后保证收益及同金额重训的一致性 |
| [事件与主机计时](results/device/tables/ledger.csv) · [核时间](results/device/tables/kernels.csv) · [带宽](results/device/tables/diagnostic.json) | 同输入冷启动的 3 项独立探针，首批测量与被拒轨迹另存 |
| [换机规划](results/planning/budgets.csv) · [完整阈值](results/planning/thresholds.json) | 三个有效筹码深度、两张牌、每组 174,936 对的显存需求和过线数，只作规划 |
| [六步提名](results/prefix/tables/routes.csv) | Q 高面前六个报价独立选入围，按实测分项重算成本 |
| [融合摊牌](results/wide/tables/paired.csv) · [全量差分](results/wide/evidence/proof.json) · [对照](results/wide/tables/comparison.json) | 相同输入、相同停止条件，四份短测和两份完整求解 |
| [同输入的两种摊牌核](results/wide_device/tables/per_round.csv) | 另做设备探针，比较每轮 DRAM 读写量和训练核时间 |
| [原始测量索引](results/evidence/sha256.json) | 两牌各自目录的 jobs.jsonl、control.json、每次原始常驻采样及独立校验，另有校准数据 |
