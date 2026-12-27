# Solver experiments · 求解器研究

[English](#english) · [简体中文](#简体中文) · [W1–W4](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md) · [Catalog / 实验索引](../docs/research/catalog.json)

## English

The [W4 paper](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/paper.zh-CN.md) reports repeated times to first query. W5 investigates a reversal in strategy quality. W6 examines a branch, a weighting rule and graph replay. These are exploratory measurements on the same synthetic development inputs. All percentages for half NashConv use the 20 bb root pot. Time to solution (TTS) includes the independent FP64 audit, reopening the archive and returning the first root query.

**W5 — When does the reversal start?** On Q♠9♠4♥ both settings deteriorated at round 203. The [dense traces](results/w5.json) cover every round from 188 through 229 in addition to the original checks. The 31 shared checkpoints match W4 in both seats' expected values and best responses. Both final policy digests also match. Forty extra checks per run change the elapsed time. Use W4 for the published speed comparison.

**W6 — Which branch moved?** After a big-blind check, the small blind's current probability of betting 15 bb rose from 0.61% at round 201 to 14.43% at round 204. The average policy used 0.52% at round 204. For each policy, divide the mass of the third action by the mass reaching that decision after accounting for card removal. The [aggregates](results/w6.json) locate a lead for a counterfactual test. They cannot establish causation.

**W6 — Did speed improve?** We tested one new multiplier for the previous average at round t, `((t−1)/t)² × ((t+127)/(t+128))³`. Signed regret updates were unchanged. The candidate reached the threshold 16 rounds earlier on the first flop. Each setting ran once per board, so repeatability and holdout performance remain open. A separate fixed-work test paired 32 single-round CUDA graph launches with 16 two-round launches. Full regret and average state digests and EV/BR values matched. Training time improved 4.08% in one pair and worsened 2.20% in the other. Both pairs had to improve by at least 1%. Neither candidate became a default.

## 简体中文

[W4 论文](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/paper.zh-CN.md)给出重复计时。W5 追查策略偏差反弹，W6 分别研究下注分支、平均策略权重与图回放。均沿用两张合成开发牌的设定，半 NashConv 以 20 bb 根底池为分母。达标首查耗时包含独立 FP64 复验、存档重开和首次根查询。

**W5 · 反弹从哪一轮开始？** Q♠9♠4♥ 的两组偏差都从第 203 轮开始回升。[轨迹](results/w5.json)在原有检查点外，逐轮覆盖第 188–229 轮。与 W4 共有的 31 个检查点上，两席期望收益及最佳回应值相同，两份最终策略摘要也相同。每组增加 40 次检查，正式速度对照沿用 W4。

**W6 · 哪个分支变化明显？** 大盲过牌后，小盲当前策略下注 15 bb 的条件频率从第 201 轮的 0.61% 升至第 204 轮的 14.43%，此时平均策略仅为 0.52%。分别按两种策略计算，剔除撞牌后用第三个动作的概率质量除以该节点的到达质量。[聚合数据](results/w6.json)支持定位线索，因果判断仍需固定其他分支做替换试验。

**W6 · 是否提升速度？** 每轮将旧平均表乘数改为 `((t−1)/t)² × ((t+127)/(t+128))³`，保留原有带符号遗憾更新。第一张牌提前 16 轮达标。每种配置每张牌仅一次，重复性与留出牌效果未验证。另做固定 32 轮图回放，提交从 32 次减至 16 次。完整遗憾表、平均表摘要和 EV/BR 一致。两对训练耗时一对改善 4.08%，另一对变慢 2.20%，未达到每对至少改善 1% 的门槛。两项候选均未改动默认路径。

## Measurements · 实测

| W5 · Q♠9♠4♥ | Minimum / 窗口最低 | Peak / 窗口最高 | First qualifying round / 首次达标轮 |
| --- | ---: | ---: | ---: |
| γ=2 | 0.21587% (202) | 0.65914% (223) | 512 |
| γ=3 | 0.17853% (202) | 0.80794% (219) | 464 |

| W6 · 0.1% | γ=3 rounds / 轮 | Dynamic rounds / 动态轮 | γ=3 TTS (s) | Dynamic TTS / 动态首查 (s) | Dynamic FP64 / 动态复验 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q♠9♠4♥ | 464 | 448 | 114.41 | 109.35 | 0.09107% |
| 8♥7♦2♣ | 256 | 256 | 72.50 | 72.35 | 0.08446% |

## Offline checks · 离线复核

Retired W1–W4 runners are recoverable from the [fixed historical source](../docs/research/archive-0da8eb11.md). The original result fixtures consumed by W5/W6 remain live. / 历史复跑请使用固定源码。

```sh
python -B tools/research-index/check.py --verify-archive
python -B research/verify.py
python -B research/test_verify.py
```

Python 3.11+, standard library. Checks cover arithmetic, checkpoint ordering, W4 control identities, state equality and query timing. [Export](export.py) requires the original local runs. The repository omits private inputs, machine identifiers, raw per-hand traces and archive files. New GPU timings and independent recomputation of all hand-level values require those inputs and the matching research build.

Python 3.11 以上标准库即可核对数值、检查点顺序、W4 对照身份、状态一致性和首查计时。[导出器](export.py)需要原始本地运行目录。仓库不分发私有输入、设备标识、逐手原始轨迹或策略档。硬件重测与逐手重算还需相应的输入与实验构建。
