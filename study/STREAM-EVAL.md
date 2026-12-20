# Streaming fixed-policy evaluation / 三街整树流式求值

[stream_eval.py](stream_eval.py) and [stream_eval.cpp](stream_eval.cpp) implement
the [Study value definitions](CONTRACT.md) on a full worker tree. They evaluate
one frozen average strategy for both seats. There is no training, best response
or convergence test in this pass.

## Host requirements / 环境

Use Python 3.11+, NumPy and a C++20-capable g++ (Windows x64 UCRT64).
The first call builds a CPU library under `target/study/` from the evaluator
and the [worker hand scorer](../cuda/worker/native.cpp). The cache key covers
the sources and flags. A separate digest checks the cached binary. Rebuild
after toolchain changes by starting with an empty study build directory.
A CUDA runtime and GPU are unnecessary. The offline reader does not load
the native evaluator.

## Contract / 接口

Call `study.stream_eval.evaluate(fp, game, tree)` inside the same pinned session
as [reader.metadata](../cuda/worker/reader.py). The caller owns the stream
and checks its identity before closing it. The generator seeks to byte zero,
then reads each policy bank in order. It yields turn groups 1 through 49,
followed by the flop trunk (group 0). Consume and release each group before
requesting the next. All planes are contiguous little-endian FP32.

| Tuple member | Layout |
| --- | --- |
| group | Turn ordinal starting at 1 in game.cards, or 0 for the trunk |
| values | [template node, EV or EQ, seat 0 hands then seat 1 hands]. Channel 0 is display EV in bb, channel 1 is equity in [0,1]. |
| strategy | Raw RLP FP32 average accumulators in template decision order, then action, then actor hand. Board-blocked hands have zero padding. |
| action_ev | Same flat layout as strategy. Each value is in bb at the decision, before paying for the action. |

Normalize live strategy rows once in FP64, with uniform play for an all-zero
row. Retaining the original accumulators avoids changing the reference
frequencies through an extra FP32 rounding. Read-side logic uses the board
and joint mass to hide unreachable values, blocked strategies and fold equity.
A numeric placeholder has no conditional meaning in those cases.

## 算法与边界

- 翻牌先按冻结策略分别传播两席到达向量，各转牌组复用每条边界历史的两席权重。组内只保留当前递归路径上的向量。存储量随当前模板节点数乘两席手牌数之和增长，不展开全树手牌对矩阵。
- 每张完整牌面按牌力排序。严格小于和严格大于两次扫描计算赢、输质量。总相容质量扣掉两张手牌各自的阻断量并补回重复扣除的同组合。若剩余质量低于总量的十万分之一左右，逐项重算该手的相容和，避免相减消掉极小权重。该阈值不做截断。
- 权益按当前对手范围直接摊牌。翻牌的每对相容私牌有 990 种无序转河组合，转牌有 44 张合法河牌。平局各得一半。行动后本席面对的对手范围和牌面不变，子节点复用本席相容质量及权益。
- 递归返回对手到达加权的中心收益，单位为 cbb。行动者按本手策略加权子树，对手直接求和。动作 EV 包含零频合法动作。转牌和河牌机会层分别除以 45 和 44，保留有序行动历史。各组回传的翻牌边界向量以 FP64 累计，最后还原翻牌节点值。
- 展示值先除以相容质量，加上根底池的一半和本席已投入额，再除以 100。弃牌时退回未匹配筹码。折算后，弃牌动作价值为零。最终 EV、EQ、动作 EV 平面受 FP32 舍入影响。

## Verification / 验证

`python -B -m unittest study.test_stream_eval` compares every reachable
hand and legal action in a synthetic three-street tree against the independent
[pairwise evaluator](evaluate.py). It also checks a short all-in with an
opponent whose only compatible hand has weight 2⁻⁹⁰.
