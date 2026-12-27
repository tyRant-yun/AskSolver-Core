# GPU NodeLock · 完整三街约束训练

[独立入口](lock_worker.py) 在 Windows x64 的单张 GPU 上求受限均衡。输入博弈、常驻显存保护、筹码单位、发牌与下注规则采用[原 worker 协议](PROTOCOL.md)。原 `worker.py solve` 保持无锁。两个入口都没有 CPU 求解回退。离线查询、准备锁与独立验算可以使用 CPU。

## 从参考策略重求解

先按 [worker 说明](README.md) 构建主机 DLL。参考档为已有的完整 `.rlp`，输入文件须与该档中的原始字节一致。用[离线分析器](../../study/README.md)导入同一参考档，保留可信的 Study 摘要。以下命令在仓库根运行，参数变量对应已有文件或新路径。

```powershell
python -B -m study.gpu_bridge $study $studyDigest $rules $locks
python -B cuda/worker/lock_worker.py plan $inputFile --reference $reference --locks $locks
$receipt = python -B cuda/worker/lock_worker.py solve $inputFile $newRlp --reference $reference --locks $locks --dcfr --rounds 16 | ConvertFrom-Json
if (-not $receipt.ok) { throw ($receipt | ConvertTo-Json -Depth 8) }
python -B cuda/worker/lock_worker.py open $newRlp --manifest $receipt.manifestSha256 --locks $locks --reference $reference
python -B cuda/worker/worker.py query $newRlp '[]' --manifest $receipt.manifestSha256
```

`$rules` 是 [Study 规则列表](../../study/LOCKS.md)。例如在有相应动作且参考频率可行的博弈中，下面两条规则分别为手工锁与总频率约束。

```json
[
  {"path":[],"kind":"manual","rows":{"3d4d":{"check":0.3}}},
  {"path":[1],"kind":"aggregate","action":"fold","deltaPp":10}
]
```

[桥接器](../../study/gpu_bridge.py) 将路径转为相对翻牌根的动作下标和发出的牌。EV 规则由 Study 从整份决策报告生成逐手整行 `plan`。GPU worker 读取生成后的概率，校验目标和参考策略。它不重新计算 Study 报告和温度分配，也无法单靠 RLP 复核 `reportSha256`。请保留可信的 Study、规则和锁文件。RLP、原始范围与逐手锁都留在本地。

## 交接与身份

* 每个命令进程返回一行 JSON，协议为 `riverline-cuda-lock-worker/1`。`plan` 在 CPU 检查布局和输入，`estimatedGpuBufferBytes` 已含额外锁数组。`solve` 支持 `--timeout`、`--cancel`、`--cap`。资源不足整次拒绝。新路径发布与退出码同原协议。
* 锁文件为最多 16 MiB 的 UTF-8 JSON 对象。字段为 `format="riverline-gpu-locks/1"`、`inputSha256`、`referenceManifestSha256` 及 `requests`。摘要为小写 64 位十六进制。列表接收 [Study 构造器](../../study/locks.py)生成的 1 至 1024 个请求，每个决策最多一条。检查每步动作、公共牌、行动者、有序动作、原始组合、概率可行性和发牌阻断。合法但自身到达为零的组合可锁。
* 推荐始终传 `--reference`。读取器校验参考档完整性、摘要、输入，接受原 worker 算法和 W4 γ=3。总频率和 EV 整行锁必须提供参考档。纯手工规则可仅绑定调用者声明的参考摘要，此时回执 `referenceVerified=false`。训练从新策略开始，参考档仅提供约束的依据。
* 输出仍为 `riverline-resident-policy/1`。原查询器按可信 `manifestSha256` 读取策略。清单内 `summary.nodeLock` 单独记录原始锁文件字节摘要 `locksSha256`、参考身份、锁定行数（含冻结祖先）、GPU 增量字节、受限与解锁指标及目标。锁入口的 `open` 强制同时核对外部清单摘要和锁文件字节。对使用参考档生成的结果再传 `--reference` 会复查逐行策略及频率。更改锁文件空白也会导致摘要不符。
* 常规算法标识和策略布局沿用原协议。构建摘要额外覆盖三个锁运行模块、[CUDA 源码](nodelock.cu)与[实际加载的 PTX](nodelock.ptx)。这些文件不进入旧 worker 的构建清单。

## 算法与结果

默认交替 CFR+ 线性平均（1–512 轮），`--dcfr` 选择交替 DCFR(1.5, 0, 2)（1–4096 轮）。仅支持固定轮数的 `equilibrium`，无延迟平均、中间停点或固定对手 `response`。达到轮数上限时 `quality=not-evaluated`。

[训练图](lock_training.py)只为被约束的信息集额外分配数组。首次传播前把可行策略写入原后悔槽。原遍历利用该策略传播双方到达、归约反事实收益，并按自身到达累计平均。每个席位和转牌分组更新末尾，稀疏核从独立的自由动作后悔表算出下一轮的可行策略，覆盖被约束的槽。无须每轮把策略搬回主机。

* 逐手锁中，自由动作按正后悔匹配分配剩余概率，正部全零时平分。增量为动作收益减去自由动作条件混合的收益。全锁行直接保留输入。最终一次验算前恢复指定概率，零到达行也保留可行策略。受约束行可按比例归一化后落盘，档内累计量不可用来续训。
* 总频率锁固定同席祖先的完整参考策略，若同时给祖先下规则则拒绝。逐手目标动作概率组成向量 x，参考联合质量归一化后为 w。GPU 按参考自身到达乘以「目标动作收益减去其余动作条件收益」做自适应投影梯度上升。二分求共同乘子，把更新值投影到 `0 ≤ x ≤ 1` 且 `w·x = target`。目标动作以外的条件策略按自由动作后悔更新。策略表与遍历为 FP32，投影、权重和分数背包比值使用 FP64。初始 x 各手均取目标值。与 Study CPU 的全动作投影相比，两者可行域一致，迭代轨迹不同。
* 核验先聚合相容对手手牌。受限最佳回应逐层处理固定概率及剩余概率上的最优动作。总频率锁按收益增量乘自身到达与参考质量之比做分数背包，参考质量为零的手牌直接择优。解锁最佳回应逐席解除自身限制，对方保持输出策略。
* `nodeLock.restricted` 和 `nodeLock.unlocked` 均含两席根居中 `evBb`、`brBb`、`gainBb` 及半 NashConv 的 bb 值和根底池百分比。原 `gpu` 字段报告解锁回应。`targets` 分列 `reference`、`target`、输出按参考权重计算的 `onReference`、按新到达计算的 `achieved`。最后一项在不可达时为 null。写档前对指定概率及参考权重目标复核，绝对误差超过 0.000002 则拒绝。

## 验证

`python -B cuda/worker/test_lock_worker.py` 在主机检查规则拒绝和 packed 地址。已构建 DLL 并装有 Study 的 NumPy 时，设置 `$env:RUN_CUDA='1'` 后同一命令在实卡上训练两份小局，重开存档并用 Study CPU FP64 独立重放 EV 与两类最佳回应，阈值为 0.00005 bb。它核对输出策略的收益，不要求不同更新规则逐轮一致。

PTX 使用与[已有核](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/emit.py)相同的 NVRTC 12.9.86 和参数离线生成，运行时无需 NVRTC。验证编译产物时将对应 DLL 置于该脚本的 `LIB` 路径，在仓库根运行以下命令。

```powershell
python -B -c "from benchmarks.profiling.emit import KERNELS,LIB,compile_source; p=KERNELS.parent/'nodelock.cu'; assert compile_source(p.read_text(encoding='ascii'),LIB).encode('ascii')==p.with_suffix('.ptx').read_bytes()"
```
