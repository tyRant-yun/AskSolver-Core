# Full-tree Study · 全树离线研究

[Study](README.md) · [Evaluation / 求值](STREAM-EVAL.md) · [Lock bridge / 请求生成](GPU-BRIDGE.md) · [CUDA training / 约束训练](../cuda/worker/NODELOCK.md)

A verified worker policy can cover all three streets. The producer evaluates
one turn bank at a time. The default writer uses [S3 Standard](S3.md). Physical replay requires NumPy, zstandard and the native CPU library. This works
for ordinary and locked policies. Training stays on the originating machine.

完整翻后树使用 `study.stream`，CPU 有界重求解仍用 `study.build`。两种研究档
由 [open_study](store.py) 按文件头识别。输入的 RLP 清单摘要、输出的 Study
清单摘要、可执行读取器的文件摘要属于三个独立对象，交接时须分开保存。

## Run from the repository root / 从仓库根运行

Use a new output path. Prepare the [host compiler and NumPy](STREAM-EVAL.md).
The example starts from a verified standard worker archive and its receipt.
When importing a historical W4 gamma-3 policy, append
`--algorithm alternating-dcfr-1.5-0-3-f32/1` to the producer command.

```powershell
$source = Get-Content target/base.json -Raw | ConvertFrom-Json
$result = python -B -m study.stream target/base.rlp $source.manifestSha256 target/full.rls --storage full --progress | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Study production failed' }
$result | ConvertTo-Json | Set-Content target/full.json -Encoding utf8
python -B tools/study/pack.py target/viewer.pyz --physical
python -I -B target/viewer.pyz target/full.rls $result.manifestSha256 node
python -I -B target/viewer.pyz target/full.rls $result.manifestSha256 verify
```

For a re-solve use that Study and its digest with the lock bridge, and the
original RLP as the GPU reference. Apply the same stream command to the new
policy and its own receipt. Use [compare](../tools/study/README.md) for
like-for-like paths. A fixed-policy export evaluates the strategy as saved.
Inspect `meta.nodeLock` for constraints, both best-response diagnostics and
the reference/live frequency distinction. The export provides no convergence guarantee.

## Legacy S2 storage and limits / 旧 S2 存储与边界

The following describes the legacy produce_s2 path. See [S3](S3.md) for current limits.

- [生产端](stream.py)先校验来源。按 49 个转牌分组求值，最后写翻牌主干。每组保留
  双席展示 EV、摊牌权益、行动者原始平均策略累计量和动作 EV。按需归一化一次，
  以免参考约束多一次舍入。FP64 计算、FP32 存储，压缩本身无损。
- [块目录](blocks.py)使用 `riverline-study-stream/1`。文件首尾为 `RLSTREAM`。
  逐平面分为最多 256 KiB 的原始小端数据块，分别用 zlib 压缩。
  尾部为带块长度和 SHA-256 的 JSON 目录、8 字节小端目录长度和尾标。
  生产端按未压缩容量预检磁盘，完整写完后发布新文件，不覆盖已有路径。
- [查询端](stream_reader.py)用公共树模板重建路径和阻断后的到达权重。打开时核对目录，
  按需核对块。完整 `verify` 会复读所有块。每个打开档案的解压块缓存至多
  32 MiB，模板、目录、路径、报告和解释器另计。只有来源可信才可接收外部摘要。
- 生产内存与最大分组、求值工作区和压缩队列有关。整档不需要常驻内存。仍受
  worker 支持的博弈、单个分组内存、64 MiB 目录上限和可用磁盘限制。
  GPU 训练仍受显存约束。单次固定轮数求解、价值导出与首次可查必须分别计时。
- 研究档含私有范围、原始博弈与策略。不可把私有档、工作目录、锁请求或配置提交到公开仓库。
