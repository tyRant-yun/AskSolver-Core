# Study v1 分析报告

[reports.py](reports.py) 只读 [Study 存档](STORAGE.md)，运行时仅依赖 Python 标准库。
节点、发牌、策略比较和跨牌面汇总只读摘要。逐手查询按页查到匹配项即停，范围查询读取该席所有页。
所有接口均返回可直接编码为 JSON 的字典。

```python
from study.store import Study
from study import reports

with Study(file_a, digest_a) as a, Study(file_b, digest_b) as b:
    root = reports.node(a, [])
    detail = reports.hand(a, [], 0, "AcAd")
    by_class = reports.range_report(a, [], 0)["classes"]
    changes = reports.compare(a, b, [])["delta"]  # 同局两份策略
```

示例假定两档同局且席位 0 包含 AcAd。路径相对所选子树根，动作从 0 编号，发牌使用如
`"9s"` 的实体牌。金额为 bb，动作标签中的整数为 cbb，100 cbb = 1 bb。
EQ、到达、频率和 EQR 都按比值返回。席位数组按 0、1 排列，动作数组与 `actions` 同序。
详见[数据契约](CONTRACT.md)。

## 单局查询

| 接口 | 返回值与解释 |
| --- | --- |
| `node(db, path)` | 原摘要及两席 `eqr`。含公共牌、节点类型、行动者、动作、`potBb`、`absoluteReach`、`frequencies`、`ev` 与 `eq`。 |
| `hand(db, path, seat, combo)` | 顶层保留逐手字段，另附 `node`、`seat`、`handClass`、`blocked`、`eqr` 与下述损失。两张牌可交换次序，输出沿用存档顺序。 |
| `range_report(db, path, seat)` | `node`、`seat`、总 `jointMass`、逐手 `rows` 和 `classes`。按 AA、AKs、AKo 等 169 类建稀疏字典，仅列范围内出现的类。每类含 `combos`、`jointMass`、质量占比 `share`、EV、EQ、EQR 和行动者频率。 |
| `chance(db, path)` | 仅接受机会节点。返回父摘要 `node` 和逐牌 `cards`，每项含子摘要、`card` 和 `probability`。 |
| `compare(db, other, path)` | `gameId`、`before`、`after` 和 `delta`。差值为后者减前者。含到达、EV、EQ、EQR、频率差及百分点差 `frequencyPp`。 |

**条件值。** EV 为节点显示收益，EQ 为过牌至摊牌的胜率加半数平局。
EQR = EV / (EQ × potBb)。零分母、未知输入、不可达局面的条件值为 `null`。
弃牌终局可以有 EV 而没有 EQ。任一侧缺失时差值为 `null`。零到达手牌仍可有供审计的策略。
零频率合法动作仍可有真实的 `actionEv`。

**动作损失。** 仅对有完整动作 EV 的到达手牌计算。`bestEvBb` 取最大动作 EV，
`actionLossBb` 逐项给出最大值减该动作 EV，`strategyLossBb` 为最大值减本手当前混合策略 EV
（浮点负尾差截至零）。分析只改变当下的一次选择，后续执行原策略，不能据此推断整树可利用性。

**权重。** 同一节点的牌类统计按 `jointMass = reach × opponentMass` 加权，考虑双方底牌的相容性。
每张候选公共牌的条件概率为子节点绝对到达除以父节点绝对到达，已含阻断和发牌概率。
例如转牌后，给定双方底牌有 44 张合法河牌，但汇总所有可能底牌时最多有 48 张候选。
父节点可达时完全受阻的牌概率为 0，父节点不可达时所有条件概率均为 `null`。
子到达总和与父到达不符时拒绝报告（相对容差 1e-9）。

**比较边界。** 两策略须有相同非空 `gameId`，并匹配路径、公共牌、节点类型、行动者、
有序动作、此前行动线与节点底池。两侧各用自己的到达范围，差异可以包含到达范围变化的影响。

## 跨牌面汇总

```python
# 同一机会节点后沿两张不同河牌到达对应的决策。各给一份外部权重。
result = reports.aggregate([(db, [*turn_path, "4c"], 1),
                            (db, [*turn_path, "5d"], 1)])
```

`aggregate(samples)` 接受一系列 `(db, path, weight)`。输入须有相同非空 `contextId`、
街道、节点类型、行动者和有序动作。返回的 `line` 按路径保留历次行动者、完整菜单及选择下标，
将实体发牌替换为 `{"deal": true}`。不同下注金额或菜单次序会触发拒绝。
按 v1 契约缺省 `currency` 为 bb，显式非 bb 会被拒绝。额外的 `units` 声明也须一致。
不存在的路径或组合抛出 `KeyError`。输入不相容或权重非法抛出 `ValueError`，不会跳过样本。

- 外部权重 w 为调用方指定的样本先验，必须有限、非负且总和为正。重复样本重复计入。
  返回 `samples` 逐项列出路径、牌面、权重、窗口内绝对到达 r 和有效权重 m = w × r。
  选定子树根之前的概率如需计入，应包含在 w 中。窗口内发牌概率已计入 r。
- `totalWeight` = Σw，`reachWeight` = Σm，`absoluteReach` = Σm / Σw。
  `unreachableWeight` 为 r = 0 的样本外部权重之和。
- EV、EQ 与频率分别在可用样本上按 m 加权平均。EQR 在 EV 和 EQ 同时已知的样本上计算
  **Σ(m × EV) / Σ(m × EQ × potBb)**。例如等有效权重、底池均为 3 bb 的两个样本，
  (EV, EQ) 分别为 (0.5, 0) 和 (1.5, 0.5)，汇总 EQR 为 2 / 1.5。第一项的 EV 仍进入分子。
- `coverage.ev`、`coverage.eq` 和 `coverage.eqr` 各按两席返回，决策节点另有
  `coverage.frequencies`。每项给出可用与缺失的外部权重 `knownWeight`、`missingWeight`，
  以及有效权重 `knownReachWeight`、`missingReachWeight`。
  `reachCoverage` = 可用有效权重 / Σm。不可达样本计入缺失外部权重。
  EQR 覆盖率衡量分子和分母输入是否成对可用。全体不可达时条件值和到达覆盖率均为 `null`。

定向复验使用 `python -B -S -m unittest study.test_reports`。
[手算用例](test_reports.py) 覆盖存档重开、多页范围、实体阻断、未选动作、发牌守恒、差值和跨牌面缺失值。

### 轻量发牌导航（chance-menu/1）

`chance_menu(db, path)` / JSONL `{"op":"chance-menu","path":[...]}` 仅返回
`schema`、`gameId`、物理 `path`、`board`、`absoluteReach`、
`probabilityStatus` 及 `cards:[{card, probability}]`。
候选牌的顺序与旧 `chance` 一致（按实体牌索引，49/48 张）。
根据父节点两侧到达范围计算相容底牌组合质量 M 和包含候选牌 c 的
质量 B(c)，条件概率为 (M-B(c))/M/(52-|board|-4)；近零相减回退到
该牌阻断后的直接相容质量计算。M=0 时状态 unreachable、概率 null；
M>0 时状态 known，完全受阻的牌保留合法位置并返回 0，不剪掉。
若远小于正常数值范围的绝对到达发生下溢，条件概率仍以可表示的父质量计算。
相对守恒测试 1e-9，不读取任何子节点 EV/EQ/策略；物理分块读者只读父路径策略。
旧行索引档用已认证子摘要实现同一轻量合同，不改变存档。
完整 `chance` 报告继续提供各牌子摘要、EV、EQ、策略和原有检查。
JSONL `meta` 向后兼容地附加 `readerProtocol: "chance-menu/1"`；底层
存档 meta 与单次 CLI meta 不修改，老产品可继续使用原协议。

### 已存值档的策略优先接口（stored-values/1）

JSONL `meta` 仅对受支持的 S2 / 物理 S3 值档附加
`valueReaderProtocol: "stored-values/1"`。普通导航可查询
`strategy-node`、`strategy-range`；返回原节点/范围策略及实体权重，
节点附 `valueStatus:"stored-deferred"`，EV/EQ/EQR/action EV/损失均明确
缺省为 null（不是数值 0，也不是无此牌）。显式 `node` / `range`
等原值接口继续读取真实已存值与原修正规则，结果不变。
不将已经保存的值与 policy-only 的未物化值混为一谈。
旧读取器/行式存档未宣告能力时保持原合同。

物理存档策略读取复用原实体牌与既有 positive-simplex 编解码器，不创建 Replay。
前街历史 zstd 帧共封策略/值/行动 EV，认证和原始解压仍覆盖整帧，
但仅解出策略数组；河牌值修正和 Replay 仅在显式值查询执行。
两个缓存共享原 32 MiB 解码保留上限；超限策略银行最多由单请求临时持有一份，
请求结束即释放。显式值查询一次读出节点值和行动 EV 两个小切片，
即使所在整个银行超限也不重复 Replay，缓存节点切片，不增加整银行保留上限。
完整读回/校验与存储格式不变。

### 固定策略档的终局贡献（fixed-policy-attribution/1）

在可用的混合调度器上，只有真实策略读取器的元信息声明
`policyAttributionProtocol` 后才允许请求 `metric="attribution"`。针对完整实体树、
转牌或河牌、有联合到达的行动席。冻结平均策略，不重新求解。非行动席、
零到达或翻牌节点没有此结果。只读策略、逐牌菜单和独立权益均不触发遍历。

逐一走公开边，按双方实际到达扣除手牌与公共牌冲突。转牌到河牌的每对合法
私牌均摊至 44 张河牌。转牌弃牌直接结算。原生回放得到终局筹码值，
扣除从所选节点开始的净投入，单位 bb。每手的概率和贡献均以该手条件化。

- 六类顺序为己方弃牌、对手未行动即弃牌、对手行动后弃牌、仅过牌摊牌、
  跟注摊牌、主动下注或加注后摊牌。摊牌按行动席在所选节点以来最主动的操作归类。
- 同次遍历另外按第一个行动与终局类型分解，组合范围以原始联合权重加权。
  校验条件概率、实际平均策略、每个行动的加权 EV 和节点 EV。
- 调度键包含档案、物理路径、请求类型和行动席。结果复用有界缓存。
  公开节点最多 50,000 个，超限返回 `VALUE_LIMIT_ATTRIBUTION_NODES` 和已观察到的最小数量。
  可取消。只发布完整且来源仍一致的结果。
