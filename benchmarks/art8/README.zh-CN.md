# ART8 · 八组含抽水牌局的达标时间

[English](README.md) · **简体中文** · [协议](PROTOCOL.md) · [历史基线](baseline.csv) · [全部检查点](results.json) · [逐项对照](diagnostics.json)

[G6 · 对照 TexasSolver GPU](G6.md)在 3BP1、BIG2、SRP1 比较混合精度摊牌、FP32 状态与显存布局，增加配对计时。

[G5 · 三组开发对照](G5.md)分别验证到达传播、河牌前缀写入和正遗憾折扣，并将 G4 八组成绩与其他 GPU 求解器对照。

[G4 · 完整八组复测](G4.md)使用统一配置，逐组对照 G1 与 ART/GTO 公布的时间。

[G2 后续实测](G2.md)只覆盖 3BP1 与 BIG2，比较摊牌合批、到达传播融合、裁剪无效写入与四次方平均权重。下表仍为完整 G1 八组基线。

[G3](G3.md) 沿用这两组，测试河牌分段扫描、终局直读与负遗憾折扣。

G1 在 RTX 4070 SUPER 12 GB 上由 **4/8 提升到 8/8 达标**。原先能跑完的四组，逐组计算旧版耗时除以新版耗时，中位数为 **2.04 倍**。同四组相对 [ART/GTO 公布时间](https://artgto.com/benchmarks/)的耗时倍数中位数由 20.66 降至 10.05。新版八组的中位数为 **11.06 倍**。

| 牌局 | 转牌组 | ART/GTO 秒 | 原版秒 | G1 秒 | 双席轮数 | CPU 复算 | 峰值 MiB | G1 / ART |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4BP1 | 49 | 0.577 | 6.924 | 5.090 | 200 | 0.048481% | 429 | 8.82× |
| 4BP2 | 36 | 0.589 | 10.586 | 4.848 | 200 | 0.048167% | 541 | 8.23× |
| 3BP1 | 36 | 8.352 | 263.113 | 130.951 | 875 | 0.049493% | 2,167 | 15.68× |
| 3BP2 | 36 | 6.898 | 160.988 | 77.743 | 500 | 0.046624% | 2,273 | 11.27× |
| BIG2 | 23 | 20.538 | VRAM | 332.900 | 650 | 0.049202% | 6,629 | 16.21× |
| SRP1 | 36 | 32.324 | VRAM | 435.994 | 825 | 0.049048% | 6,743 | 13.49× |
| BIG1 | 36 | 38.408 | VRAM | 416.937 | 625 | 0.046203% | 8,169 | 10.86× |
| BIG3 | 49 | 50.274 | VRAM | 431.187 | 625 | 0.049516% | 8,515 | 8.58× |

2026-12-20 单次串行计时。Windows 11，驱动 610.88，Python 3.12.13，NumPy 2.4.6。计时包括训练和达标检查，截止到半 NashConv 首次不高于根底池的 0.05%。不含初始化、独立复算、存档和查询。峰值为 WDDM 记录的进程本地显存，VRAM 表示训练前显存预算不足。八组最终策略均由 CPU 展开全部物理发牌复算，EV 与 BR 的最大差异小于 0.000002 bb。

对手数据采用 ART/GTO 0.9.74 在 TexasSolver GPU 树上的公开成绩。我们按公开菜单重建[行动树](games.json)。按同构和强制动作折算后，前四组决策数一致，后四组相差约 0.22%。缺少逐节点同树证明和统一第三方裁判，倍数只用于工程定位。额外验证 4BP1 时仍为 200 轮，复算数值完全相同，耗时变为 5.985 秒。表内保留首轮成绩，单次计时有波动。

## 提速来自哪里

3BP1 固定 25 轮，原版 7.682 秒，更换河牌内核后 5.963 秒，再加花色同构后 4.539 秒，最后压缩训练状态后 4.224 秒。训练状态从 4,558 MiB 经同构降至 3,347 MiB，压缩后为 1,674 MiB。单独更换河牌内核时，4BP1 和 3BP1 的第 25 轮双席 EV、BR 均与旧实现完全一致。加上同构和压缩后，累加顺序及精度会改变达标轮数。

[独立 CUPTI 采样](profile_run.py)显示，3BP1 每轮训练的内核调用由 6,901 次降至 5,083 次。摊牌和到达概率传播分别占内核累计时长的 37.73% 和 31.06%，旧版为 49.70% 和 23.64%。采样数据单独用于归因。准备好 profiling 依赖后使用 [build_tools.py](../profiling/build_tools.py) 构建，再运行 `python -B benchmarks/art8/profile_run.py target/art8/trace`。

## 复现

在仓库根目录执行。第一段仅用 Python 3.11+ 标准库复核公开记录。第二段用于重建八组牌局并实测，需 Windows x64、支持 C++20 的 UCRT64 g++、NVIDIA 驱动、NVML 和空闲显卡。建议在独立 Python 环境中安装依赖。只有带 `--audit` 的命令会启动 GPU 求解。每次运行使用新目录，在本轮输出目录新建空文件 `STOP` 可中止。

~~~powershell
python -B benchmarks/art8/verify.py
~~~

~~~powershell
python -m pip install numpy==2.4.6
python -m pip install --target target/profile-nvrtc nvidia-cuda-nvrtc-cu12==12.9.86
python -B cuda/worker/build.py
New-Item -ItemType Directory -Force target/art8 | Out-Null
curl.exe -fL https://artgto.com/benchmarks/artgto-open-benchmark.zip -o target/art8/public.zip
python -B benchmarks/art8/verify.py --pack target/art8/public.zip
python -B benchmarks/art8/bench.py target/art8/plan --river --compact --iso --plan
$env:OPENBLAS_NUM_THREADS = '1'
python -B -u benchmarks/art8/bench.py target/art8/g1 --river --compact --iso --audit
python -B benchmarks/art8/verify.py --run target/art8/g1
~~~

## 三项架构改动

* [河牌摊牌](river.cu)把两次扫描缩为一次。两个线程束分别处理全局牌力顺序和阻断列表。若合法对手权重极小，剔除确定被阻断的大权重后再算，降低浮点相消误差。[独立探针](river_probe.py)用逐对枚举验证。
* [训练状态](state.py)只压缩转河两街的遗憾和平均策略表。E6M9 用 1 位符号、6 位指数、9 位尾数，按轮次改变舍入阈值。翻牌和更新计算保留 FP32。溢出会中止，舍入可改变收敛路径。[定向测试](state_test.py)覆盖格式和累积误差。
* [花色同构](iso.py)要求花色置换后翻牌与双方带权范围完全不变。转牌训练只保留 49、36 或 23 组代表牌。[GPU 回填](iso.cu)将每次物理发牌的收益映射回对应手牌。河牌仍完整遍历。[小局验证](iso_test.py)同时检查拒绝错误归并和展开还原。
* [实验适配器](backend.py)在独立进程按已知源码片段派生现有 worker 的变体。版本漂移时拒绝运行，需要重新审查适配。[独立 CPU 复算](replay.py)解码平均策略，展开全部物理发牌，重算双方策略收益与最佳回应。正式 worker 接口、存档和产品读取器保持原样。

做诊断可将 `--audit` 换为 `--probe 25 --spots 4BP1 3BP1`，依次测无开关、只加 `--river`、加 `--river --iso` 和三个开关全开。固定轮数探针不计成绩。已有 NVRTC 时用 `--nvrtc` 指定 DLL 目录。

原始记录中的提交号是实测时检出的基线。实测源码经 Git 规范换行后提交为 `3f17861`，当时的原始摘要包含测试文件与 Windows 换行。后续改动在准入前核对行动树，等待复算结束再写入成功状态，并规范化源码摘要。对照内核请使用逐项 PTX 摘要。
