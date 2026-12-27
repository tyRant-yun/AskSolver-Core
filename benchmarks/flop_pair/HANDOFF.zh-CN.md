# HU 翻牌两档研究交接

## 基线

2026-12-21 在 tyRant-yun/riverline-solver 核对工作树、旧交接和未推送提交后执行 `git fetch origin`。本机 main 仍为 `2065cb1`，本地缓存的远端 main 从 `9671bcb` 更新至 `377620f2346d80ac23d9602029615b931db2d5dd`（PR #28）。从该提交新建独立工作树与 `codex/hu-pair-discovery-20261221`。未重置旧树，未更换原有分支的上游。

## 来源与去向

| 来源 | 处理 |
|---|---|
| 12 月 13 日交接，worker `5f607c8`、建树 `4638982`、回放 `66c8729` | 仅校对。当前 [worker](../../cuda/worker/README.md) 已提供规则、预检、存档和读取器。树的具体语义以当前 Game 和 Tree 为准。 |
| `3fd7ed6`、`0ae3ec1`、`b13571c`、`60ae5cd`、`5f83a39` | 旧分支保留原型、480 河牌回放及负结果。冻结对手的河牌回放不能回答新金额下的三街重适应。 |
| `bf66001`、`17ed936`、`6253f54`、`53973d8`、`8acfd4d`、`c7a1d04` | 主线已有 DCFR、独立 FP64 复验、物理范围、归档摘要及常驻校验。直接导入当前版本。与 `02e450d` 比对，discount.py、menus.py、response.cpp、telemetry.py 内容相同，runner.py 和 evaluate.py 沿用主线扩展接口。 |
| `6c896dd` 及 `716eaeb` 至 `b2e3bf6` 的旧菜单、重放、配对策略、17 次测量 | 仅历史对照。旧 20 bb 根底池和 671 × 451 组合不同，结果和缺失命令保留在 `codex/hu-menu-lab-20261214` 的历史中。本轮复用主线 [SRP 输入规范](../hu_srp_acceptance.mjs)，只读核验私有 HU 参考。 |
| `4281003`、`37c9041` 的金额脚本及主线 [live_prices](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/live_prices.py) | 固定轴单档、显式全下或合成小局的实验设计不迁入。新入口直接搜索整数 cbb 对。 |
| `766cb90`、`02e450d` 及其未提交 profiling 文件 | 原地保留 kernels.py 修改、README、brief、check_showdown、emit、integrity 和 results。已另存离线核过的六次完整求解与六次探针。旧总耗时 2367.39 s，严格复验占 82.4%，未完成整轮提速对照。 |
| `b69a96e` 和 `0505a14` | 前者已在主线历史。后者为独立未推送的半精度河牌平均策略实验，本轮不用。G6 的含抽水实验与本轮无抽水、全 FP32 协议不同。 |

`git cherry` 只识别逐提交补丁，不能据此认定经重组后主线缺少同样功能。本分支直接依赖最新主线，未从旧树复制求解内核。12 月 13 日和 18 日交接包、旧私有范围、设备标识、旧存档均留本机。

## 新基线的变化与核查

- `01f6e6d` 只改变到达缓冲区的物理槽位，修复 IP 实体手牌较多时的覆盖。两席逻辑位置、行动、后续下注、协议版本和内存上界不变。旧策略存档仍可读，旧构建在该方向上的结果不能直接用于 P1。详见 [协议](../../cuda/worker/PROTOCOL.md) 和 [校准入口](calibration.py)。
- G6 合并了独立的 ART8 含抽水性能实验，包括摊牌核、布局和精度对照。P1 主对照走无抽水 worker 的全 FP32 DCFR 和独立 FP64 验算。已对 [ART8](https://github.com/tyRant-yun/AskSolver-Core/tree/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8) 的 results.json 与 g2 至 g6.json 中 20 种不同 features 清单执行 `fixture.tree_type()` 和 `backend.solver_class` 装配检查，确认新物理槽位仍在生成的类中。未重跑旧计时。G6 主测的 3BP1、BIG2、SRP1 在 [baseline.csv](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/baseline.csv) 中均是 OOP 更宽，布局不变。该核查不能替历史结果重新背书。
- `bbfd996` 锁定付费路线和反馈规则。共同复验与整轮调度分别见 `c120059`、`15e383d`。计分构建按源码、PTX 和 native DLL 的字节指纹识别。之后的证据、文档和审计提交不改变付费求解。P1-T 为独立问题，登记于 `aa93a74`。

## 离线入口

旧 profiling 工作树中设置 `$env:PYTHONPATH=(Resolve-Path cuda/worker).Path`，执行 `python -B benchmarks/profiling/report.py <旧证据目录> target/profile-close-review`，按封存数据重建耗时表。旧菜单用同一工作树的 `python -B benchmarks/sizing/verify.py`。新分支在仓库根执行 `python -B benchmarks/sizing/compile.py` 构建独立 worker 和评估库。新实验的复现命令见本目录 README。
