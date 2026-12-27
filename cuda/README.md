# CUDA implementation / CUDA 实现

[Windows worker](worker/README.md) · [Protocol / 协议](worker/PROTOCOL.md) · [W4 paired benchmark / W4 配对基准](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md)

The Windows x64 worker is the entry point for GPU solves. It plans a bounded heads-up flop-to-river game, checks memory, trains resident FP32 tables on one GPU, and saves a policy archive. The CPU reader validates the archive and serves per-hand action pages. The ordinary worker uses tiled showdown and defaults to alternating CFR+. DCFR with γ=2 is optional. W2–W4 experiment launchers explicitly select their training graph and candidates.

Windows x64 worker 是 GPU 求解入口。它规划受限的单挑翻牌至河牌博弈，检查显存，在单卡上训练显存常驻 FP32 表并保存策略档。CPU 读取器校验存档并提供逐手动作分页。常规 worker 使用 tile 摊牌，默认交替 CFR+，可选 γ=2 的 DCFR。W2–W4 实验启动器显式指定训练图和候选实现。

| Task / 任务 | Entry / 入口 |
| --- | --- |
| Plan or solve a public fixture / 规划或求解公开夹具 | [Quickstart](../README.md#windows-cuda-solve-and-query) · [中文示例](../README.zh-CN.md#windows-cuda-求解与查询) |
| Inspect input and legal actions / 核对输入与合法行动 | [Schema](worker/input.schema.json) · [Game](worker/game.py) |
| Inspect device traversal and audit / 查设备遍历及验算 | [Training](worker/training.py) · [Audit](worker/audit.py) |
| Reopen with a manifest and query / 用清单摘要重开并查询 | [Protocol](worker/PROTOCOL.md#命令和退出) · [Reader](worker/reader.py) |
| Find published numbers and rerun conditions / 查发布指标与重测条件 | [W1–W4 stage](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md) · [W4 evidence](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) |

The standalone CMake, PTX river audits and fixed-step primitive remain available as historical correctness experiments. Their device timings and coverage concern their own fixtures. / 早期独立 CMake、PTX 河牌验算和单步原语仍可复核，设备耗时和覆盖范围以各自夹具为准。[Historical river experiments / 河牌原语历史记录](../docs/research/cuda-river-experiments.md)
