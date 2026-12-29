<a name="riverline-solverhu-nlhe-翻后求解器"></a>

# AskSolver Core · 单挑德州扑克翻后求解器

[English](README.md) · **简体中文**

[示例](#一手合成牌) · [架构](#内核与复验) · [性能](#发布基准) · [运行](#复现) · [源码地图](#仓库导航与后续实验) · [参与贡献](#参与建设)

AskSolver Core 是 [AskSolver](https://github.com/tyRant-yun/AskSolver) 的原生求解核心，研究单挑无限注德州扑克翻后求解。输入公共牌、双方带权手牌范围、起始底池、有效后手和合法下注与加注尺度。求解器计算逐手逐动作策略，估计改用最佳回应能多赢多少，并支持下列路径的策略存档和查询。

## 一手合成牌

公共牌为 2♣ 7♦ J♥ 9♠ 4♣，底池 2 bb，双方后手各 1 bb。先行动一方等权持有 A♣ A♦ 或 Q♣ Q♦，后行动一方持有 K♣ K♦。先行动一方可以过牌直接摊牌，或下注 1 bb。面对下注的一方可以弃牌或跟注。导出的策略分别给出 AA 和 QQ 的下注频率。[公开夹具](benchmarks/cases.json) · [河牌独立验算](tests/oracle/RIVER-CROSSCHECK.md)

## 内核与复验

| 路径 | 能力 |
| --- | --- |
| Rust CPU | 河牌和转牌至河牌的参考与训练路径、有界三街训练，以及可独立重放的策略导出。[CPU 源码地图](src/cpu/README.md) · [实验性内存驻留训练器](src/cpu/COMPACT.md) |
| Windows x64 CUDA worker | 在单张 NVIDIA GPU 上以显存常驻 FP32 表训练受支持的完整三街树。规则为双方有效后手相同、无抽水、无锁定，v2 输入每街最多四次普通加注，v1 保持一次上限。读取器无需 GPU 即可验证和查询存档。[CUDA 导航](cuda/README.md) |
| 独立复验 | Python 河牌验算从 CPU 导出重建博弈。W4 在 CPU 上以 FP64 重放冻结的 CUDA 策略。两者均计算策略收益和最佳回应，先聚合相容对手手牌，再选择动作。[河牌验算](tests/oracle/RIVER-CROSSCHECK.md) · [W4 方法](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/paper.zh-CN.md) |

AskSolver 提供研究用可执行程序和 worker 协议。桌面接入和生产验收另有记录。[验收范围](docs/research/acceptance.md)

![博弈定义、训练、复验、存档与首次查询](docs/assets/pipeline.zh-CN.svg)

CFR 更新反事实遗憾并输出平均策略。CFR+ 将负的累计遗憾截为零。DCFR 折扣历史遗憾，并提高后期策略在平均值中的权重。Windows worker 默认使用交替 CFR+ 和 tile 摊牌后端，可选 DCFR 采用平方平均权重（γ=2）。W4 在同一份 W2 实验训练图上比较 γ=2 与立方平均权重（γ=3）。[算法](docs/research/ALGORITHMS.md) · [Worker 协议](cuda/worker/PROTOCOL.md)

## 离线策略研究

[Study 使用指南](study/README.md) 介绍逐手锁、EV 引导的频率偏差和固定参考权重的总频率约束。可在 CPU 上复算有限子树，或用[独立 GPU 入口](cuda/worker/NODELOCK.md)训练完整翻后树。[流式评估](study/STREAM.md)按转牌分组计算双方 EV、权益和动作 EV，连同策略分块写入研究档。[离线查询器](tools/study/README.md)读取旧档只需 Python 标准库。[Study S3](study/S3.md) 为双引擎提供整档容量限制和河牌按需 CPU 重放。[容量与误差实测](study/S3-RESULTS.md)。

[翻牌研究档基准](benchmarks/flop_save/README.md)对照 AskSolver CPU、GPU、postflop-solver 与 TexasSolver 的求解、保存、首查、资源占用和精度。TexasSolver 仅导出翻牌。

## 发布基准

W4 在 RTX 4070 SUPER 上测量截至达标首个根查询的总耗时。每张翻牌采用 671 × 451 个合成组合、20 bb 根底池、90 bb 有效后手和 1,150,908 个公共节点。每张牌按 ABBA 顺序每种配置各运行两次。验收要求同树半 NashConv ≤ 根底池的 0.1%，通过独立 CPU FP64 复验后实际重开存档并查询。半 NashConv 是双方最佳回应额外收益的平均值。

| 翻牌 | γ=2 均值（秒） | γ=3 均值（秒） | 耗时降幅 | γ=3 轮数 |
| --- | ---: | ---: | ---: | ---: |
| Q♠ 9♠ 4♥ | 121.36 | 106.09 | 12.58% | 464 |
| 8♥ 7♦ 2♣ | 75.74 | 66.39 | 12.35% | 256 |

![W4 达标首查配对耗时](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/results/elapsed.svg)

只有 8♥ 7♦ 2♣ 进入 90 秒，两张牌都未进入 30 秒。GPU 进程本地显存峰值约 4,369 MiB。到达权重传播候选通过逐位差分，计时批次受外部负载干扰，速度影响仍待确定。W3 深度档在 768 轮封顶，半 NashConv 为根底池的 0.039178%，未达到 0.03% 目标。W4 的实测范围为同一 GPU 上的两张开发牌。公开合成输入和脱敏测量支持离线复核及重新做硬件试验。历史私有范围和原始策略档留在本地。[W4 证据与重测](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) · [基准图集](benchmarks/README.zh-CN.md)

### 从性能数字追到算法

[W5 与 W6](research/README.md)追查了 Q♠ 9♠ 4♥ 的收敛反弹。第 203 轮起，两种平均权重下的偏差都开始回升。大盲过牌后，小盲下注 75% 底池的当前频率从第 201 轮的 0.61% 增至第 204 轮的 14.43%，但平均策略当时只下注 0.52%。下一步需要替换该分支并复算最佳回应，才能检验因果关系。

动态折扣在这张牌上提前 16 轮达标，在另一张牌上轮数相同。每组仅一次。两轮图回放减少了 CUDA 提交次数，未稳定提速。这些候选仍处于实验阶段。

[ART8 外部基准](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/README.zh-CN.md)衡量八组含抽水牌局的求解达标时间，保留显存不足等失败记录。实验内核复用公开 worker 的训练循环。端到端首查仍以 W4 为准。

[P1 · 翻牌首注双金额](docs/research/p1-flop-pricing.md)对照大盲过牌后的固定两档、预排搜索和反馈搜索。开发牌和留出牌分别使用真实 HU 宽范围，逐对从零训练三街策略，再在同一动作空间复算最佳回应。输入保留在本机，搜索轨迹和常驻采样可离线复核。

## 复现

在仓库根目录运行。CPU 示例需要 Rust 1.85.1 和 Python 3.11+。以下命令使用 PowerShell。

### CPU 河牌导出与复验

构建河牌导出器，独立验算脚本会调用它运行半池和非对称夹具，分别核对 32 和 332 项，包括收益、最佳回应和到达概率。非 Windows 系统请去掉二进制路径的 `.exe` 后缀。

```powershell
cargo +1.85.1 build --offline --locked --release --manifest-path src/cpu/Cargo.toml --target-dir target/quickstart/cpu --bin river-export
python -B tests/oracle/compare_rust.py target/quickstart/cpu/release/river-export.exe
```

### Windows CUDA 求解与查询

需要 Windows x64、Python 3.11+、支持 C++20 的 UCRT64 `g++`，以及提供 CUDA 和 NVML 的 NVIDIA 驱动。公开夹具为先行动两手、后行动三手，展开物理转牌和河牌。`plan` 无需 CUDA。两轮训练用来走完写档和首查流程，策略质量标为未验证。查询在 CPU 上运行，并校验求解回执中的清单摘要。

```powershell
python -B cuda/worker/worker.py plan cuda/worker/small.json
python -B cuda/worker/build.py
$archive = "target/resident/small-$([guid]::NewGuid().ToString('N')).rlp"
$receipt = python -B cuda/worker/worker.py solve cuda/worker/small.json $archive --rounds 2 | ConvertFrom-Json
if (-not $receipt.ok) { throw ($receipt | ConvertTo-Json -Compress) }
python -B cuda/worker/worker.py query $archive '[]' --manifest $receipt.manifestSha256
```

### 纯离线证据复核

用 Python 标准库即可复核合成小局和 W4 发布数据。

```powershell
python -B benchmarks/verify.py
python -B tools/research-index/check.py --verify-archive
python -B research/verify.py
```

## 仓库导航与后续实验

| 查找内容 | 入口 |
| --- | --- |
| 规则、筹码单位和源码布局 | [工程导航](docs/README.md) · [IR 协议](docs/research/ir-protocol.md) |
| 公开记录、对照条件与历史结果 | [实验索引](docs/research/README.md) · [机器可读目录](docs/research/catalog.json) |
| 范围编辑与测试 | [离线范围编辑器](tools/range-studio/README.md) · [河牌 Oracle](tests/oracle/RIVER-CROSSCHECK.md) · [可信门禁](tools/solver-gate/README.md) |
| 配置与执行 | [实验参数](configs/README.md) · [公共调度](benchmarks/framework/tts_run.py) · [训练](cuda/worker/training.py) · [归档查询](cuda/worker/reader.py) |
| 当前研究目标 | 近期目标为 30 秒内达到同树 0.1% 并返回首查。先验证反弹分支，再分解验算与存档成本，并在留出牌面检验泛化。长期方向为交互式扑克研究平台。 |
| 来源与贡献 | [源码来源](docs/research/source-provenance.md) · [贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) |

## 参与建设

欢迎开发者、研究者和独立复核者参与，也欢迎无需编译求解器的贡献。AskSolver Core 是探索 CPU/GPU 性能、大规模博弈树、数值精度与存储、策略恢复、自适应下注尺度以及求解算法（含热启动）的入口。这些是开放的研究方向，并不代表全部已经实现。

- 阅读[共同开发方向](https://github.com/tyRant-yun/AskSolver/blob/main/ROADMAP.md)，在 [AskSolver Discussions](https://github.com/tyRant-yun/AskSolver/discussions) 交流想法或实验。
- 在 [Core Issues](https://github.com/tyRant-yun/AskSolver-Core/issues) 报告可复现的内核问题。欢迎独立复现、负面结果、文档修正和小型 PR。
- 从[贡献指南](CONTRIBUTING.md)选择适合的本地入口、验证方法和证据要求。

## 开源许可

自研求解器与原创工程文档采用 [AGPL-3.0-or-later](LICENSE)。第三方依赖、研究数据与 CUDA 驱动/工具链仍遵守各自条款，详见[许可范围](LICENSE-SCOPE.md)。
