# Study v1 · Solver handoff / 求解器交接

The CPU re-solver operates on a bounded, complete public subtree. The
[streaming producer](STREAM.md) also evaluates a full worker policy with
the same value units and path semantics. No hidden pruning.
The consumer runs without a GPU, CUDA, NumPy or the source solver archive.
CPU 重求解处理明确限定的完整子树。流式评估支持全树策略。超限拒绝，不静默裁树。查询端可脱离原始存档与求解器。

## Units and identity / 单位与身份

See [model.py](model.py). Seat 0 acts first postflop. A physical hand is two
concatenated cards. The path is relative to the selected root, encoded as a
JSON array of zero-based action indices and dealt card strings. For each
decision preserve the ordered action labels, using integer street commitments
in cbb. One bb is 100 cbb. All reported monetary values use bb.

Root-centred seat 0 payoff is zero sum, e.g. half the initial pot plus the
loser's net contribution on a win. Node-display EV for seat s is its centred
value plus half the initial pot plus its contribution (refund unmatched chips
on a terminal fold). A decision fold is worth zero. Equity is checkdown
win probability plus half ties, not the probability of winning under future
actions. EQR uses display EV divided by equity times node pot and is null
for zero denominator. At chance nodes each compatible private deal gives
each remaining legal card probability 1/(52 - board length - 4).

联合质量 jointMass = 本手到达权重 reach × 相容对手到达质量 opponentMass。
聚合按联合质量加权。不可达的条件值为 null。行动者选定动作一次，之后按冻结策略
执行得到 actionEv；包括原来概率为零的合法动作。全范围偏差以参考策略的到达范围
为基准，按百分点指定。重求解后另报实际达到频率。锁定归属绑定输入、路径、
有序动作、席位与实体组合。受限最佳回应与解锁最佳回应分开。

## Interfaces / 接口

- `study.evaluate.reports(game, policy)` yields one JSON-compatible dict per
  path, in any order. `study.rlp.load(path, manifest, prefix=(), **limits)`
  returns (Game, Policy) for a verified worker archive. No implicit fallback.
- `study.locks.plan(report, *, action, delta_pp, temperature)` returns a
  JSON-compatible full-row lock request built from the baseline decision
  report. Temperature is a positive fraction of node pot. `study.solve.solve(game,
  policy, requests, *, rounds, mode)` returns (new Policy, JSON-compatible
  diagnostics). Modes "equilibrium" and "response" (fixed opponent).
- `study.store.write(path, meta, reports)` consumes the report iterator,
  publishes a new archive atomically and returns its external manifest digest.
  `with study.store.Study(path, digest) as db:` exposes db.meta (dict),
  db.page(path, seat, start=0) (report with only selected rows, at most 100,
  and retained summaries), db.summary(path) (report without rows),
  db.children(path) (list of immediate child summaries). JSON array or tuple
  accepted for path. Start is a zero-based hand offset per seat.
- `meta` is a finite JSON object with game, provenance, constraints and
  evaluation scope. Reject duplicate paths, incomplete or corrupt data.
  Report format below, both seats' vectors in game order. No NaN or Infinity.

```text
path: array, board: array, kind: decision|chance|terminal, actor: 0|1|null,
actions: string[], potBb: number, absoluteReach: number (chance included),
frequencies: number[]|null, ev: [bb|null,bb|null], eq: [fraction|null,fraction|null],
rows: [seat0rows,seat1rows]
row = {combo, reach, opponentMass, jointMass, eq, ev, strategy, actionEv}
```

Only the actor has strategy and actionEv arrays. For a legal, zero-mass
hand preserve the policy for audit but leave conditional values null.
Product views must distinguish a missing value from a measured zero.
