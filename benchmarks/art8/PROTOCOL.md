# ART8 v1 · Riverline external benchmark / 外部性能基准

Frozen on 2026-12-20 against the [official open pack](https://artgto.com/benchmarks/artgto-open-benchmark.zip) and [method](https://artgto.com/benchmarks/method/). Pack SHA-256 `ac5ee0909521dbda079f9864682a198095f824fdd740804b62eebd35a958531b`. Reference series from ART/GTO 0.9.74 on its TexasSolver GPU trees. These are vendor results. [Riverline baseline](baseline.csv) is one prior local run with a dedicated rake adapter, not unmodified production worker output.

Always account for 4BP1, 4BP2, 3BP1, 3BP2, BIG2, SRP1, BIG1, BIG3. Use the supplied physical combos and weights after board removal. Units 100 chips per bb. Rake 5% on matched chips up to 300, no extra fee rounding. Unmatched bets returned. Ties split the fee. Use all three streets, including OOP leads after calling. Round a pot percentage half-up after matching, respect the last increment and 100-chip minimum. Last raise is a shove. Add a shove at matched SPR ≤1.95 and turn a size into a shove if the resulting SPR ≤0.2. These are reconstructed conventions. Matching decision counts after suit folding and all-in check accounting cannot establish identical trees. Single-raised counts differ by about 0.22%.

One round updates both seats. Check every 25 through 1600 at most, with a 900 second per-case guard. Pass at the first measured half NashConv ≤0.05% of the root pot, calculated from both BR gains over each player's own EV. Include checks and synchronization, exclude setup, persisted experiment logs, export and independent replay. Report VRAM refusal, timeout, failed validation and iteration limits separately, with no substitution. Use an otherwise idle single GPU and record hardware, precision, algorithm, input and build identity. Separate diagnostic and scored runs. For speed ratios compare only common passing cases and report coverage. W4 time to first query remains a separate target.

正式基准采用完整八组，冻结范围、牌面、金额、抽水、行动和质量门槛。原始成绩不覆盖。任何降精度、同构归并或算法变化均须显式命名并单独验证。未跑、超预算与未收敛都不能当成成功或零秒。

## G1 acceptance / 验收

Use all three flags and `--audit` on one build. [games.json](games.json) binds each published spot to its pot, the hash of the spot plus the action templates, and the G1 layout. The original pack is required to rebuild those templates. The [offline check](verify.py) recomputes quality from each pair of EV and BR values, checks the first crossing, and requires independent physical replay for completed runs. A successful check can include accurately recorded failures. Coverage is reported separately. The 900 s safety guard stays active during setup and replay, even though neither contributes to solve time.

EV and BR are in bb relative to the pot midpoint. With pot in chips, percentage equals `5000 × ((BR₀ − EV₀) + (BR₁ − EV₁)) / pot`. At each completed GPU solve, decode the average policy, undo suit permutations and evaluate all physical turn and river outcomes on CPU in FP64. Every seat EV and BR must agree within 0.0002 bb. A passing solve additionally requires CPU half NashConv ≤0.05% of pot. This replay checks evaluation of the stored policy. It does not assert that quantized updates follow the FP32 trajectory.

G1 开启全部三项候选与独立复算。使用筹码计底池，使用 bb 计 EV 与 BR。抽水使双方 EV 之和小于零，需要分别扣除双方自己的 EV。重放时把平均策略还原到每个物理发牌组合，逐席核对 EV、BR，最大容差为 0.0002 bb。只在 GPU 首次达标且 CPU 复算同样达标时计入成功。验算衡量已存策略的质量，不能保证压缩训练与 FP32 经过相同的迭代路径。
