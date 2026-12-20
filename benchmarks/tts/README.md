# Riverline · 三街可查询解计时

[W1–W4 阶段总览](STAGE.md) · [W4 两板复测](w4/README.md) · [论文工作稿](paper.zh-CN.md) · [公开输入](results/input.json) · [逐检查点与微测数据](results/measurements.json)

本目录记录一次单卡探索。验收对象为固定行动树上的策略。完整时间从派发前计至实际重开、独立 FP64 复验及首个根查询返回并通过检查。时间上限为 30 秒，标准精度为根底池的 0.1%。具体停止点和未达标样本同样保留。

## 直接复核数据

在仓库根目录运行 `python -B benchmarks/tts/verify.py`。需要 Python 3.11+，不使用 GPU 或第三方包。脚本核对输入摘要、检查点前缀、按双方最佳回应复算的半 NashConv、复验误差、时间分项、原始事件中位数和配对胜组。它不能用公开摘要重建 GPU 运行或逐手策略。原始回执中的设备标识、进程号、策略档与本地路径不进入公开包。

`jobs` 按真实运行顺序记录，时间单位为秒，`half_pct` 是根底池百分数。`tts_s` 是尝试的外层墙钟，只有 `passed=true` 时才是达标 TTS。`phases` 是求解阶段互斥分项，`query_s` 另计。`train_s` 来自 GPU worker 的训练墙钟，与 `phases.training_s` 重叠。`events` 每段为每 1,176 行的微秒数，ABBA 中 A 是现有适用内核，B 是候选。`wins` 以每组两段之和比较。`proof` 保存微测候选与参考逐位差分的分组结果。

## 从源码复现

以下硬件实验从仓库根目录执行。上一节的公开数据复核只需要 Python。硬件路径需要 Windows x64、Python 3.11+、NumPy、支持 C++20 的 UCRT64 g++、NVIDIA 显卡、NVML 和 Windows GPU 进程显存计数器。实测使用 RTX 4070 SUPER 12 GiB、驱动 610.88。预留至少 20 GiB 磁盘，使用空的 target。每次只运行一个 GPU 作业。保留失败目录，不复用已存在的输出。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$p = 'benchmarks/profiling'
python -m pip install --only-binary=:all: --no-deps --target target/profile-nvrtc nvidia-cuda-nvrtc-cu12==12.9.86
python -B benchmarks/sizing/compile.py
python -B "$p/emit.py"
python -B "$p/check_showdown.py" target/v01-checked.json --synthetic
python -B "$p/w2/check.py" target/w2-proof.json --proof target/v01-checked.json
python -B "$p/w3/tts.py" target/w3-standard --target 0.1
python -B "$p/w3/tts.py" target/w3-explore --target 0.5
~~~

深度档单独运行 `python -B benchmarks/profiling/w3/tts.py target/w3-deep --target 0.03`。若达到轮数上限仍未通过，启动器会保留结果并以非零状态退出。单独运行 `python -B benchmarks/profiling/verify_tts.py target/w3-deep`。仅当证据有效才可继续，`passed=false` 仍须作为未达标记录。初测三档使用扩展参数前的启动器，仓库保留原版 [tts_initial.py](../profiling/w3/tts_initial.py)，可将三档命令的 `tts.py` 替换为该文件复现原始脚本摘要。

~~~powershell
python -B "$p/w3/tts.py" target/w3-gamma3 --target 0.1 --gamma 3
python -B "$p/w3/probe.py" target/w3-probe
python -B "$p/w3/refine.py" target/w3-refined3 --gamma 3
python -B "$p/w3/refine.py" target/w3-refined2 --gamma 2
python -B "$p/verify_tts.py" target/w3-standard
python -B "$p/verify_tts.py" target/w3-gamma3 --gamma 3
python -B "$p/verify_tts.py" target/w3-refined3 --gamma 3 --refined
python -B benchmarks/tts/export.py . target/public-tts
python -B benchmarks/tts/verify.py target/public-tts
~~~

导出器先验证所有作业的完整本地证据，再按字段白名单生成新目录。γ=3 使用独立算法标识、归档读取与工作进程。常规 worker 不接受该实验档。复算时若未达标，请保留该尝试，禁止修改原检查点或把不同轮数推算为实测时间。

## 版本与比较范围

研究基线 `0360139f9b16071415b1883ae00c551f648b64bc`，实测版本另含 W1–W3 实验源码。使用 `package.py . <新文件.zip>` 生成带 SHA-256 清单的最小文本源码包。包内不含 CUDA 运行库、DLL、用户输入、原始回执或策略档。原始硬件数据只留在本地。当前样本量没有满足[主仓完整性能验收](../PERFORMANCE-GPU-ACCEPTANCE.md)的冷热配对和跨案例要求，不宣称跨产品胜出。
