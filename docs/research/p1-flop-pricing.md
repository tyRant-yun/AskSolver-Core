# P1 · Two flop prices / 翻牌首注双金额

The fixed, predetermined and feedback-driven menus were compared at SB's first bet after a BB check, not as generally optimal bet sizes. Start with the [frozen design](../../benchmarks/flop_pair/settings-v1.json) and [six matched routes](../../benchmarks/flop_pair/results/tables/routes.csv). Fixed and adaptive answers are not interchangeable; do not pick a new default from those cases alone.

**为什么保留这次事故。** DRAM 采样器嵌入求解进程后，WDDM 非本地占用从 77,594,624 升到 85,987,328 字节；这 8 MiB 的测量开销足以使样本被常驻性检查拒绝。[失败收据](../../benchmarks/flop_pair/results/device/previous/rejected-receipt.json) 和 [时间线](../../benchmarks/flop_pair/results/device/previous/rejected-timeline.json) 留在主线。以独立进程采样，再用相同轮数和策略/EV 身份比对，而不是调松判据。完整研究还有固定预算偏差、前缀选择和不能把 GPU OOM 记作 GPU 成功等边界，见[完整工程报告](https://github.com/tyRant-yun/AskSolver-Core/blob/4e81cc22e38f1442bb6451672c721ef1353efdb5/benchmarks/flop_pair/REPORT.zh-CN.md)。

**Reproduce without running a solve.** The 197 published measured/derived files and their [hash index](../../benchmarks/flop_pair/results-index.json) are recoverable from the immutable Git tree. The main checkout and the 0.5.1 solver are not the worker/FP64 engine that produced these historical measurements: a source-drift error there is correct. Use a separate checkout at the measured replay environment:

```sh
git fetch --no-tags origin 4e81cc22e38f1442bb6451672c721ef1353efdb5
git worktree add --detach ../core-p1-replay 4e81cc22e38f1442bb6451672c721ef1353efdb5
(cd ../core-p1-replay && python3 -B benchmarks/flop_pair/review.py)
```

This stock, unmodified command checks all result files, two board ledgers, the FP64 source identity/recorded bounds, device data and regenerated tables; it does not rerun the GPU, regenerate private inputs or independently recompute every historical solver value. Public replay uses Python with NumPy available; the new full training run still requires original private HU data and compatible hardware. Archive transport identity is [0da8eb11](https://github.com/tyRant-yun/AskSolver-Core/tree/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/flop_pair), the same P1 subtree as the replay revision. The four later documentation link corrections remain in [the former main checkout](https://github.com/tyRant-yun/AskSolver-Core/tree/0870f3256752e163b70c84626eb9506b5cdc9c17/benchmarks/flop_pair). Run the [archive gate](../../tools/research-index/README.md) to authenticate archived bytes. Resume research from its measured commit or a separately pinned successor; do not compare a new worker to records from the old one as though nothing changed.
