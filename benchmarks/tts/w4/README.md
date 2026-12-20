# W4 · 三街首查时间与传播内核

[W1–W4 阶段总览](../STAGE.md) · [调研与时间预算](research.zh-CN.md) · [两张牌面的实测图](results/elapsed.svg) · [逐手根策略对照](root_review.py)

[论文工作稿](paper.zh-CN.md) · [公开数据](results/measurements.json) · [Q♠ 9♠ 4♥](results/Qs9s4h.json) · [8♥ 7♦ 2♣](results/8h7d2c.json) · [前一轮 W3](../README.md)

## 离线复核

在仓库根目录用 Python 3.11 以上运行。仅依赖标准库。公开数据不含设备标识、原始策略档或私有范围。完整复核要求每个试验都有可验证记录。通过数据核对和达到耗时目标是两件事。

~~~powershell
python -B benchmarks/tts/w4/verify.py --interrupted-only
python -B benchmarks/tts/w4/verify.py
python -B benchmarks/tts/w4/analyze.py
python -B benchmarks/tts/w4/plot.py
python -B benchmarks/tts/w4/test_w4.py
~~~

- `interrupted` 保留最初的三个合格解与一次运行中拒绝，仅核对这一部分和硬件差分用第一条命令。失败样本的 `spent_s` 是已消耗的时间。
- `panel` 为另起目录的复测，两张开发牌分开比较，A 为 γ=2，B 为 γ=3。每张牌固定运行 A1 B1 B2 A2。只有 `passed=true` 时才能把 `tts_s` 当作达标耗时。
- `fixed` 只衡量算子，同样的顺序中 A 是原传播，B 是按父节点传播，均用 γ=2。要求 32 轮后 50 块策略的组合摘要相同，并核对第 16、32 轮的收益与最佳回应以及最终 FP64 验算。
- `pilots` 存放独立探索。端到端候选仅在固定轮数比较通过后启用对应传播优化。
- `root_review` 只保留根策略汇总。公开复核可重算范围总变差距离并检查逐手汇总的界限。逐手重算需要本地存档，在仓库根目录执行 `python -B benchmarks/tts/w4/root_review.py .`。该命令只读已完成的 w4-confirm 存档，不调用 CUDA。
- 所有 `half_pct` 均为根底池百分数。两席最佳回应收益以 bb 计。所有 `phases` 互斥，合计为 `solve_s`。设备事件与训练墙钟重叠，不累加。真实首查在求解阶段完成后单独计入 TTS。

## 从源码重测

在仓库根目录操作。沿用 [W3 硬件和依赖](../README.md) 的安装、构建与差分步骤，生成 `target/v01-checked.json` 与 `target/w2-proof.json` 即可。使用全新的输出目录，预留 40 GiB，单卡串行。Windows 的 GPU Process Memory 计数器须可读。若原机处于忙碌状态，等待负载回落后再开始。以下命令不要求复现最初的显存拒绝。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$p = 'benchmarks/profiling'
New-Item -ItemType Directory -Path target/W4-GPU
python -B "$p/w4_reach.py" --emit $p
python -B "$p/test_w4_reach.py"
python -B "$p/test_w4_discount.py"
python -B "$p/test_w4_pairs.py"
python -B "$p/w4/differential.py" target/w4-proof.json
python -B "$p/w4/experiment.py" fixed target/w4-fixed
python -B "$p/w4/experiment.py" quartic target/w4-quartic
python -B "$p/w4/paired.py" target/w4-confirm
python -B "$p/w4_pairs.py" target/w4-confirm
~~~


初次受干扰批次保留在公开摘要的 `interrupted` 字段。历史恢复队列依赖当时的运行计划。原始实验导出器 `export.py` 需要两批实际回执与本地档案，检查后按字段白名单导出。公开核验器只读取版本库中的公开数据。
