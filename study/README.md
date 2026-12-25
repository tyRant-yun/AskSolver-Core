# Riverline Study · 离线策略研究

[Study S3 · Standard 默认存储与物理整树运行依赖](S3.md)。以下标准库说明适用于 S1、S2 与 S3 显式子树。

[简体中文](#中文) · [English](#english) · [Data contract / 数据契约](CONTRACT.md)

## 中文

用同一棵子树回答两个问题。假设对手在这个节点多弃牌 10 个百分点，我方最多能多赢多少？如果让对手在满足频率约束的前提下自己选择弃哪些牌，收益和策略会怎样变化？

生产端需要 Python 3.11+ 和 NumPy 2.x。读取端只需 Python 3.11+ 标准库。下例从仓库根目录运行，用公开合成牌局从河牌开始求解。每条命令使用新的文件名，避免覆盖结果。路径中 0 表示第一个动作，前两街双方过牌，转牌 9♠、河牌 4♣。

[CPU native-width freeze and canonical-storage design](CPU-CANONICAL-FREEZE.md).

### English

Compare an EV-guided overfold model with an opponent who can choose which hands to fold under an aggregate constraint. Run the following from the repository root using Python 3.11+ with NumPy 2.x on the producer. The distribution only requires the Python standard library. The example selects a checked-through river on a synthetic game, trains a reference strategy, then studies an increase of **ten percentage points** in folding against a 75% pot bet. Outputs must be new paths.

### Reproduce / 复现

```powershell
New-Item -ItemType Directory -Force target/study-demo
$base = @('--spec','study/examples/river.json','--prefix','[0,0,"9s",0,0,"4c"]','--train','300')
$ref = python -B -m study.build target/study-demo/base.rls @base | ConvertFrom-Json
$resp = python -B -m study.build target/study-demo/response.rls @base --locks study/examples/overfold.json --mode response --rounds 1 | ConvertFrom-Json
$opt = python -B -m study.build target/study-demo/constrained.rls @base --locks study/examples/constrained.json --mode equilibrium --rounds 300 | ConvertFrom-Json
$resp.quality.solution.responseComparison
$opt.quality.solution.targets
python -B tools/study/pack.py target/study-demo/viewer.pyz
python -I -S -B target/study-demo/viewer.pyz target/study-demo/base.rls $ref.manifestSha256 compare --path '[1]' --other target/study-demo/response.rls $resp.manifestSha256
python -B tools/study/export_html.py target/study-demo/base.rls $ref.manifestSha256 target/study-demo/compare.html --other target/study-demo/response.rls $resp.manifestSha256
```

Use PowerShell 7.3+ for native JSON argument quoting. Retain the returned manifest digests independently of the archives. An archive includes private ranges and the selected window's strategies. Distribute only authorized data. / 建议使用 PowerShell 7.3 以上版本传递 JSON。清单摘要随可信回执独立保存。存档包含范围和策略，仅分发有权共享的数据。

Open `compare.html` directly in a browser for a self-contained, interactive matrix. The HTML exporter targets compact studies. For larger archives, query the paged viewer. / 打开 `compare.html` 查看双档策略矩阵与逐手 EV。HTML 预览面向小型研究，较大的档案使用分页查询器。

### Interpret / 如何读结果

| Question / 问题 | Read / 口径 |
| --- | --- |
| What changed? / 改了什么 | [Rules](LOCKS.md) use one rule per decision. Manual rules fix individual actions. The EV model shifts probability toward low-cost deviations. The aggregate optimizer allocates a fixed reference total while freezing earlier actions of that seat. / 支持部分锁定、按 EV 平滑分配、按参考权重约束优化。 |
| Which rate? / 看哪个频率 | `targets[].onReference` uses baseline joint reach. `achieved` uses new reach and can differ or be null. / 目标按参考范围定义，重算后的实际频率可能不同或不可用。 |
| How much is the deviation worth? / 偏差值多少钱 | `responseComparison.deltaBb` subtracts the best response against the original opponent from the best response against the edited opponent. Values are conditional on the selected window. / 两次都取最佳回应，报告选定子树内的收益差，不能直接换算成整手牌的收益。 |
| Did it converge? / 收敛了吗 | Compare `restricted` and `unlocked` half NashConv in percent of the window's matched starting pot. An iteration budget alone gives no quality guarantee. / 受限和解锁单方偏离分开评估。质量诊断使用根中心 EV，浏览器和报告使用节点展示 EV。 |
| Which outputs? / 哪些报告 | [Analytics](REPORTS.md) includes nodes, hands, classes, chance, comparison and weighted aggregation. [Reader](../tools/study/README.md) supports isolated processes and a long session. / 节点、逐手、范围、发牌、双档对比及加权汇总均可离线读取。 |

### Scope / 使用边界

* To import a trusted worker archive, replace `--spec ... --train 300` with `--rlp FILE.rlp --manifest SHA256`. W4 γ=3 additionally needs `--algorithm alternating-dcfr-1.5-0-3-f32/1`. Without training, a spec starts uniform and an archive keeps its frozen policy. Prefix reach on a spec assumes uniform play. / 指定前缀之前的策略由来源决定。子树求解固定入口范围，不提供全局安全重求解保证。
* The CPU re-solver expands at most 20,000 nodes and 20 million node × hand-pair cells. / CPU 重求解仍须选择有界的完整子树。窗口结果仅代表选中的范围。
* [Full-tree studies / 全树研究](STREAM.md) support both ordinary and [GPU-constrained policies](../cuda/worker/NODELOCK.md). Use the [lock bridge](GPU-BRIDGE.md) to target decisions at any street. / 普通和锁定策略都能按组评估并离线查询。GPU 约束求解使用独立入口。
* [Study v1](STORAGE.md) stores frozen reports and paged strategies, without resumable regrets. Verify all blocks before distribution. The reader validates the manifest on open and pages on demand. / 研究档和读取器可复制到其他设备，不依赖原始 RLP、GPU、网络或训练环境。没有旧产品档案迁移或续训能力。
* [Delivery check](test_delivery.py) runs the real producer and a separately packaged reader. Use `python -B -m unittest study.test_delivery` after changing the handoff. / 交接契约变化时用一个完整小局复验生产与离线查询。
