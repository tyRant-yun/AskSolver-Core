# riverline-cuda-worker/1

## 可选 DCFR 训练布局

给 `plan`、`preflight` 和 `solve` 传入相同的开关。默认保留原有 FP32 路径。
桌面端在 `plan`、`preflight` 和 `solve` 统一传入 `--dcfr --auto-layout`，不与手工布局参数混用。
Solver 负责选择 E6M9、精确花色同构、兼容的 G6 和融合传播路径，按实际转牌共享情况复用工作区。
求解和物理策略导出需要 NumPy。使用 `trainingLayout.residentTableBytes` 对照
`gpu.state_bytes`，使用 `trainingLayout.physicalPolicyBytes` 对照原始 FP32 策略长度。
预检和计算的布局必须一致。这个选项不修改训练轮次、质量目标、行动树或硬件预算。

`--turn-iso` 与 `--e6m9` 均须搭配 `--dcfr`，可单独或组合开启。锁定训练入口不接受这两个选项。
保持无抽水、交替 DCFR(1.5,0,2)、动作顺序和平方折扣。

- `--turn-iso` 逐张固定翻牌，置换须保持双方转换到 FP32 之前的每个组合权重。
  菜单只由街和座位决定。物理发牌概率仍为 1/45、1/44。按手牌逆映射累加翻牌边界值，
  同步翻牌同构槽位。无对称性时保留 49 组。物理还原使用 NumPy。
- `--frontier-batches` 需要已生效的转牌同构。按独立的翻牌行动线分批复用到达和值缓冲区。
  `frontierBatches` 记录各批模板行数。仅重定位临时行号。各批保留完整后续子树、共同的手牌映射和全局策略偏移。
  对每席依次完成各批前向、后向和更新，再更新翻牌。预检和求解均显式指定此选项。
- `--e6m9` 使用 `alternating-dcfr-1.5-0-2-f32-packed-e6m9-weyl/1`。
  翻牌和计算保留 FP32，转河遗憾和平均策略每项 16 位，每个数组按 32 位对齐。
  舍入由轮次、动作数和动作下标确定，溢出触发设备错误。见 [e6m9.py](e6m9.py)。
- `--g6` 需要 `--e6m9` 和 NumPy，双方各至多 800 个组合。无抽水，训练以 FP32 扫描，
  对阻断后剩余质量很小、权重极小或接近相消的手牌，以 FP64 直接枚举相容对手。
  冻结策略检查使用 FP64 前缀和，输出仍为 FP32。舍入可能改变迭代轨迹和达标轮数。
  `trainingLayout.showdown` 为 `g6-no-rake/1`。
- `--fused-reach` 需要 `--g6`。转河按父节点传播，支持 1 至 11 个动作。
  对手到达在发牌时应用阻断，己方到达只供合法手牌更新使用。先按旧策略传播，
  再融合逆向求值和平方折扣更新。`propagation` 从 `edge/1` 变为 `parent-fused/1`。
- `--fast-export` 需要 `--e6m9`、NumPy 和重新构建的原生 DLL。
  `policyExport` 为 `physical-pipeline/1`。在主机上按固定顺序流水解码、置换和校验，
  CUDA 读回仍在主线程。写入时检查策略值域并生成逐段摘要。加 `--audit` 可在发布前复读。
- `--river-iso` 需要已生效的转牌同构、`--fused-reach` 和 `--fast-export`。
  固定代表转牌后再检查花色对称性。每个河牌等价类只更新一份表，按手牌反向置换
  汇总全部 48 个发牌分支，每席完成后同步同构转牌策略。`riverMapping` 为
  `exact-suits/1`，`riverGroups` 为所有代表转牌下实际保留的河牌数之和。
- `--hand-iso` 需要 `--river-iso`，标识为 `riverHandMapping=exact-suits-compact-reach/1`。
  固定翻牌、代表转牌和对应河牌，只有仍保持双方逐组合原始权重的花色置换才能共享私牌槽。
  物理手牌的到达概率独立传播。只在河牌的代表手牌更新遗憾和累计量，其他手牌从同一槽读取。
  河牌机会节点按物理顺序映射发牌和私牌，写档时按源行宽展开全部合法手牌。
  到达缓冲按实际需要写入的行分配，翻牌前缀和各批子树保持分离。该选项不改变发牌概率、
  折扣或 RLP 物理布局。新档需要识别此标识的读取器。
- `trainingLayout` 的版本为 `resident-dcfr-layout/1`。其中 `turnMapping`、`turnGroups`、
  `turnRiverStorage` 描述映射和编码。`residentTableBytes` 等于求解回执的 `gpu.state_bytes`。
  `fp32TableBytes` 始终表示全物理双表基准，`trainingLayout.physicalPolicyBytes` 为其一半。
  `estimatedGpuBufferBytes` 取实际训练布局，另计运行和设备余量。
- RLP 仍按翻牌和 49 组物理 FP32 累计量写入。主机逐组解码并还原河牌、手牌和阻断。
  旧档可重开。新算法身份需要新版读取器。S3 Full 无损保存解码后的物理累计量。
  用于精确参考锁时保留来源 RLP 及其可信摘要。
  `trainingLocalPeak`、`evaluationLocalPeak` 以各检查区间的 WDDM 采样为准，
  `exportLocalPeak` 记录导出阶段。缺样时阶段字段可缺失或为空。

~~~powershell
python -B cuda/worker/build.py
$flags = @("--dcfr", "--turn-iso", "--e6m9")
python -B cuda/worker/worker.py plan input.json @flags
python -B cuda/worker/worker.py preflight input.json @flags
$r = python -B cuda/worker/worker.py solve input.json out.rlp @flags --rounds 64 --checkpoints 16,32 | ConvertFrom-Json
if (!$r.ok) { throw ($r | ConvertTo-Json) }
python -B -m study.stream out.rlp $r.manifestSha256 out.rls --storage full --verify-quality
~~~

S3 默认容量见 [S3](../../study/S3.md)。可传入 `--limit-mib` 显式指定单档上限。
`--verify-quality` 在 CPU 上按物理发牌复算所存策略的双方最佳回应。
回执 `quality` 给出居中 EV、BR、NashConv（bb）和半 NashConv（根底池百分比）。
压缩模式使用解码后的策略，不使用显示修正。GPU 停止理由单列。

## 到达权重布局勘误

IP 组合数多于 OOP 时，旧布局的第一个转牌缓冲区可能覆盖仍需读取的翻牌自身到达权重。现在每组先排较宽一席，逻辑座位、分配总量、CLI、档案布局和策略语义保持不变。构建摘要会改变。旧档仍可读取，但若 IP 更宽，应核查累计策略的逐手流量守恒并重训受影响的结果。浮点复算与已导出策略的 EV 一致，单独这一点无法发现训练时的重叠。

设翻牌节点数为 T，手牌最大和最小宽度分别为 M、m。四个前缀各保留 MT 个位置，最后一个活跃前缀到 (3M+m)T 为止。第一个分组最早从 (T+⌈3MT/m⌉)m 开始，因而不会覆盖活跃前缀。角色交替只切换指针。

## 与 Poker Coach 的边界

对照 Poker Coach main `cced6cc` 的 `contracts/solver/{engine,general-postflop,study-bundle,gpu-execution}.ts`、`runtime/engines/{cuda-worker,independent-input}.ts` 和 `src/modules/analysis/real-domain.ts`。这是独立的 HU 翻牌起算、无抽水、无锁定、等有效后手、按输入版本限制每街普通加注次数的 CFR+ profile。产品须显式选择此规则，旧 DCFR worker、schema 8/9 的规则和现有存档保持原义。不要把 worker 接入自动 CPU 回退入口，也不要把新算法标为 `gpu-cuda-dcfr`。

产品负责冻结输入、关联 job、attempt 和 spec、管理子进程与归档信任。保留原输入文件字节的 SHA-256 和成功响应的 manifestSha256。重新打开时传入预期摘要。在本机可信目录内使用，每次尝试给一个新的输出路径和取消标记路径。完整策略存档含原始范围，应按原输入的隐私等级保存。

## 冻结文件

UTF-8 无 BOM，最大 512 KiB。[JSON Schema](input.schema.json) 描述结构，`plan` 进一步校验实际牌与尺寸语义。最小示例可直接保存。

```json
{
  "format": "riverline-resident-flop/1",
  "board": ["8h", "7d", "2c"],
  "pot": 2000, "stack": 9000, "minBet": 100,
  "ranges": [{"KdAc": 0.25, "3d4d": 1}, {"AhJs": 1, "5c6c": 0.3, "4d3d": 0.1}],
  "streetMenus": {
    "flop": [{"bet":"33%,75%","raise":"60%"},{"bet":"33%,75%","raise":"60%"}],
    "turn": [{"bet":"50%,75%","raise":"60%"},{"bet":"50%,75%","raise":"60%"}],
    "river": [{"bet":"33%,75%","raise":"60%"},{"bet":"75%,100%","raise":"60%"}]
  }
}
```

- 座位数组依次为 OOP、IP。牌按 `23456789TJQKA` 和 `cdhs` 编号。两张手牌可反序，查询按牌号对升序返回。权重是冻结范围的 [0,1] 数值，产品编辑态万分比先除以 10000。零权重不建槽。正权重必须能表示为正规 FP32。拒绝重复键、反序重复组合、自撞、撞公共牌、空范围及没有相容私牌对的局面。
- 金额为整数 cbb，100 cbb 等于 1 bb。每街两个座位都必须指定首注与加注。每个字符串为空或由最多八个逗号分隔的尺寸组成。支持至多两位小数的底池百分比、显式 jam 或 all-in，加注另支持大于 1 的至多四位小数的 raise-to 倍数 x。上限为 1000% 或 10x。不支持锁牌、抽水、@depth 或隐式补全菜单。
- `riverline-resident-flop/1` 每街至多一次普通加注，禁止额外字段。`riverline-resident-flop/2` 增加必填的顶层 `"raiseCaps":{"flop":2,"turn":1,"river":0}`，每街为 0–4 的整数。双方共享次数，首注不计，换街重置。每次按行动方的加注菜单和上一笔增量重新判断合法性。上限只限制普通加注，独立全下规则不变。
- 街初底池 P，当前该街最高投入 H。百分比 f 的目标为 H + round((P+2H)×f)，倍数 m 的目标为 round(H×m)，半分向上。应用剩余后手上限、最小首注和上次完整增量，按金额升序去重。跟平后剩余筹码 ≤ 1.5×(P+2H) 时额外开放 JAM。显式 JAM 独立于普通加注次数，短全下合法，面对全下只可弃跟。跟平全下仍展开到摊牌。
- 公共模板全部展开为合法物理转河，49×48 张有序公共牌，对相容私牌对按 45×44 计概率。发牌后只省去撞牌槽，不按权重、频率或历史合并。上限为翻牌模板 10,000 节点、每张转牌后续模板 250,000 节点和有符号 32 位索引范围。超限整单拒绝。

## 命令和退出

一个命令一个进程。除流式 serve 外，合法命令的 stdout 为一个 JSON 对象，公共字段为 `protocol`、`ok`。成功退出 0，处理失败退出 1，CLI 语法错误退出 2。缺失、截断的响应或异常进程退出均不得推断成功。

| 命令参数 | 响应要点 |
| --- | --- |
| `plan INPUT` | 输入摘要、组合数、节点数、双表、牌力、工作区、映射和描述符的字节预算。无 CUDA 调用。 |
| `preflight INPUT` | 追加 CUDA 设备 UUID、驱动 API、CUDA 与 NVML 空闲字节。admission 为 estimated 时没有占用承诺。 |
| `solve INPUT NEW.rlp [--rounds 256] [--cancel FILE]` | 在本进程重新预检和实际分配。返回 buildSha256、manifestSha256、gpu、memory、policyValidated、quality、totalSeconds 等。默认模式允许 1 到 512 轮并跑满请求轮数。可选停止规则见下文。 |
| `open ARCHIVE.rlp [--manifest HASH]` | 校验尾部、输入、布局、长度、50 个策略段摘要和指定身份，返回存档摘要、大小和求解记录。 |
| `query ARCHIVE.rlp PATH_JSON [--start 0] [--manifest HASH]` | 同样完整校验并返回一页，路径为产品 TurnPath 的动作序号与发牌数组，根为 []。 |

`serve ARCHIVE.rlp --manifest HASH` 是可选的只读长会话。启动时必须以可信收据摘要校验全部策略段和布局；成功才输出一行带 `event:"ready"` 的 JSON。每行请求为 `{"id":"root-1","path":[],"start":0}`，按输入次序回复一行 `{"protocol":"riverline-cuda-worker/1","ok":true,"id":"root-1","page":{...}}`；查询字段与 `query` 相同。单条无效查询返回 `invalid-query`，不关闭会话；请求限 8 KiB（含换行），超长、截断、打开失败或档案元数据变化会返回无请求 ID 的终止错误并退出。关闭 stdin 正常结束。同一会话在同一个只读句柄上复用已校验的布局，不重扫策略段；Windows 会话期间拒绝对该文件的写入或删除共享。输入必须来自只写一次的可信存档目录，产品不得原地改写已打开的文件；切换存档时关闭旧会话。此命令不调用 CUDA，也不取代产品的摘要信任锚。

前三个命令可带 `--cap BYTES` 和 `--timeout SECONDS`。上限 10 GiB，默认 600 秒。实际训练只使用设备 0 的单一 primary context，检查 NVML 与 CUDA UUID 相符，在分配前后、训练后及读回后核对当前上下文。预算为 min(用户上限, NVML 空闲 − 512 MiB, CUDA 空闲 − 512 MiB)，其中保留 384 MiB 运行开销。只使用 cuMemAlloc，显存不足、分配失败、CUDA 错误、温度达到 83°C、PDH 本地覆盖不足或非本地超过初始化基线均退出。WDDM 按约 50 ms 采样，不能排除采样间瞬时驱逐。

产品创建取消标记文件或发送 Ctrl+C。每两轮、各读回段及各策略段校验之间检查取消及超时，单个驱动调用或数据段不能抢占。容量估算不足返回 `gpu-out-of-memory`，其余拒绝为 `rejected` 附 message，取消为 `cancelled`，超时为 `timeout`。不提供 CPU 训练路径。硬中断可留下随机名 .partial，读取器拒绝该扩展名。正常异常清理临时文件。策略文件刷新、释放 CUDA、重读全部策略、检查摘要和所有累计量、写尾部并 fsync、最后一次取消检查完成后，在同目录以 Windows 不覆盖 rename 提交。提交是完成边界。若进程恰在提交后未送达回执，产品须按中断处理并重新核验身份，不能只看文件存在。

### 研究分支的可选停止规则

不传新参数时，原有 1–512 轮协议不变。显式指定 `--delay d`（1–512，严格小于总轮数）时，上限为 4096 轮，算法名为 `alternating-cfr-plus-delayed-linear-f32/1`。前 d 轮照常训练并保留遗憾表，在设备上清空平均表和线性计数器，后续权重为 t−d。两种算法的存档布局相同。旧版读取器会拒绝新算法。

`--checkpoints 192,256` 指定严格递增、位于延迟之后、终点之前的检查轮次（例如与 `--rounds 384` 一起使用）。终点自动加入，合计最多 64 个检查点。可选 `--target-half-pct 0.12` 在首个满足 0 ≤ GPU 半 NashConv ≤ 0.12% 根底池的检查点停止，包括恰好在终点达标的情形。目标取值为 (0, 100]，单位为根底池的百分比。达标时 `stopReason` 为 `gpu-checkpoint-target`。无目标或无检查点达标时，跑满请求轮数并记录 `iteration-limit`。`schedule` 保留实际曲线和预设计划。该停止条件不替代独立验算，`quality` 仍为 `not-evaluated`。

`--dcfr`（1–4096 轮，与非零延迟互斥）使用 [Brown 与 Sandholm 的折扣形式](https://arxiv.org/abs/1809.04040)。交替更新，保留带符号的遗憾值，匹配策略时只取正部。每轮 t 加入本轮即时遗憾后，正值乘 t^1.5/(t^1.5+1)，负值乘 1/2。平均表先乘 ((t−1)/t)² 再加本轮自身到达乘策略，归一化后等价于 t² 权重。两张常驻表均为 FP32。算法名 `alternating-dcfr-1.5-0-2-f32/1` 与两种 CFR+ 区分，不能用旧算法名读回。指令变换见 [discount.py](discount.py)，仍只加载随仓的 PTX。

## 存档和度量

可在 `solve` 命令加上 `--trace NEW.csv.gz`。监控停止后才写出采样表，列为相对启动时刻的微秒、NVML 空闲和已用字节、温度、PDH 进程本地和非本地字节、已设防的显式分配字节。最后一列为正表示分配核实后至最终读回结束的在测区间。收据含文件 SHA-256。仅有采样文件不能判定求解成功。

`riverline-resident-policy/1` 依次存储翻牌段和 49 张转牌各自的完整后续段。每段小端 FP32，动作优先、手牌次之。翻牌按树后序布局，后续按模板前序先河后转，每个节点只存合法手牌。尾部为 UTF-8 JSON、其 32 字节 SHA-256、8 字节小端 JSON 长度及 ASCII `RLFP32V1`。JSON 绑定原始输入字符串、50 段 SHA-256、算法、资源和数据校验记录。另存的 manifestSha256 是信任锚。文件保存平均策略累计量，未保存可续训的后悔值。

`query` 返回决策、机会或终态。动作对象给出 kind 和适用的 toCbb、jam，序号从 0 开始。机会节点列出 deals。决策页按行动席返回最多 100 个连续原始组合，包括已被发牌阻挡的行。阻挡行 strategy 为 null，其余归一化，累计量全零时均匀。reach 是自身权重乘路径行动频率，compatibleMass 是未撞牌的对手到达质量。absoluteReach 另含公共发牌概率。可供产品读取三街策略，不包含 StudyBundle 要求的逐手 equity、actionEv 和对象索引，不能直接登记为 `riverline-hu-study/1`。

`solve` 写入每段时检查长度，要求策略累计量有限、非负且不超过实际累计轮数的线性权重和。`policyValidated` 表示策略值域通过。默认 `archiveVerified=false`。加 `--audit` 后在追加清单前复读全部策略段，比对 SHA-256 并复验值域，成功才返回 `archiveVerified=true`。历史收据没有此字段。重开 RLP 仍检查全部策略段。`gpu` 中的根 EV 和 BR 来自最后一次实际执行的 CUDA 检查点，单位为 bb。`stopReason` 记录上述停止原因，`quality` 固定为 `not-evaluated`。产品须依独立验算判定收敛。`gpu.train_s` 只含训练提交与同步，`totalSeconds` 从命令开始处理至成功提交，含准备、训练、GPU 检查、读回、归档与完整性校验，不含解释器启动及之后的重开。

## GPU 直接生成 S3 Full

从仓库根目录构建 worker 原生库和 Study 主机求值库。使用新的输出路径。下面的命令适用于
满足精确转牌同构和 G6 限制的牌局，手工指定的布局参数也应传给 `plan` 和 `preflight`。

```powershell
python -B cuda/worker/build.py
python -B -c "from study.stream_eval import _library; _library()"
python -B cuda/worker/worker.py solve game.json study.rls --dcfr --turn-iso --e6m9 --g6 --fused-reach --fast-export --river-iso --frontier-batches --hand-iso --rounds 400 --checkpoints 64,100,125,150,175,200,225,250,275,300,325,350,375 --target-half-pct 0.5 --direct-full --full-workers 10 --full-limit-mib 12288
```

- `--auto-layout-v2` 是独立版本的自动布局选项，替换 `--auto-layout`。它在河牌共享可用时核算
  私牌双表、到达工作区和额外映射，只有净节省为正才启用 `riverHandMapping`。
  `layoutSelection.netBytesSaved` 为两种布局的缓冲计划之差。旧参数、布局重建和物理发牌不变。
- `plan`、`preflight`、`solve` 均接受 `--direct-full`。需要 DCFR 和快速导出，可配合任一自动布局版本。
  `fullPlan` 描述研究档估算、编码保留和每任务字节。预检同时检查编码器身份与系统提交余量。
  输出卷和库限额由调用方按真实目标检查，求解器启动和写入时再次检查。
  直写成功回执按训练及导出阶段分别报告 `residency`，两个阶段均受设备上限和非本地增长检查。
  新档 provenance 附物理 quality 和 targetHalfPct，未指定目标时后者为空。
  其余手工优化开关仍按各自条件生效。需要 NumPy、Study 源码、可用的 Zstandard 和主机求值库。
  Full 的 3072 MiB 是建议目标，示例显式设置单档上限 12288 MiB。训练前和写档时检查估算及实际字节上限。
- 默认在生成物理策略时校验值域并记录块摘要，不重新扫描文件。加 `--audit` 可在发布前回读目录和全部块。
  回执顶层与 `study.archiveVerified` 同步标记是否完成扫描。未扫描时 `study.verifySeconds=0`。
  读取各块时仍检查摘要，未提前扫描的坏块可能在首次访问时才被发现。
- 仅本路径返回 `policyExport=gpu-direct-full/1`。顶层和 `study` 内的 `manifestSha256` 均绑定
  S3 目录。使用 `study.store.open_study(path, digest)` 打开。需要策略锁定或 worker 的
  `open/query/serve` 时应保留常规 RLP 工作流。
- GPU stopping target and physical quality are recorded separately; the candidate contract below governs a physical target miss.
  `quality` 给出物理 EV、BR 和 half NashConv 占底池的百分比。与普通 RLP 相同，
  `totalSeconds` 不含解释器启动和重开。完整用户等待时间另由外部进程计时。
- `study.readbackSeconds` 统计转河代表组读回，已包含在 `study.evaluateAndWriteSeconds` 内。
  `study.policyReadbackBytes` 包括翻牌，排除求解中的诊断读回。显存轨迹的受监测分配下限
  在销毁训练图并释放临时区时调至常驻静态数据及平均策略的大小。详见 [S3 说明](../../study/S3.md)。

### Direct Full 生命周期和失败恢复

- Direct Full 的 `--timeout` 只约束准备、训练和 GPU 停止条件检查；训练完成且 GPU 已达要求后单独启动 `--save-timeout`（默认 600 秒，范围 1–86400）。普通 RLP 的 `--timeout` 仍为整个命令期限。两者均是协作式期限：外部调用方需为 Direct Full 预留训练、保存、恢复三段时间及有界退出余量，而不是只等待训练期限。
- GPU 已达目标，但物理 FP64 复算跨越目标时，如果物理结果有效、GPU/FP64 差异仍在合同内，则强制完整重读校验各压缩块，只提交明确的固定策略候选。返回 `qualityTargetMet=false`，写入 provenance 同名字段；不能把它当作目标已达。未指定目标为 null。物理复算与 GPU 差异超限仍拒绝 Full，并且不会放宽原有容差。
- 保存阶段失败且 GPU 平均策略仍可安全读回时，在 `--recovery-timeout`（默认 600 秒）内尝试把同一策略导成完整、独立、逐 bank 校验过的 RLP。成功路径不会生成第二份文件，只有失败恢复才增加磁盘 I/O。原失败返回 `ok=false`、`phase=save`、`code=save-timeout|save-io|save-rejected`，同时提供 `recovery.kind=frozen-policy`、`archivePath`（本机绝对路径）、`manifestSha256`、`archiveBytes`。原 Full 路径不存在。恢复档保留所有物理分支的平均策略，不含 regret/训练状态，**不是续训 checkpoint**。可使用 `python -B -m study.stream RLP_PATH DIGEST OUTPUT.rls --storage full --fast-full --verify-quality` 重新完成归档，无须重新训练。
- 恢复仍遵守显存有界、磁盘/库容量、目标路径不覆盖约束。失败时返回原错误及 `recoveryError`，不留下可被当作完整结果的部分文件。显式取消时不启动恢复工作。设备完整性失效、进程硬终止或空间不足不能保证保留策略；不得将失败恢复档标示为已达精度的解。
- Direct Full 先在同目录原子提交唯一 `.<outstem>.<32hex>.candidate.rls`，仅设备验证/关闭、用户指定的 trace 及其余期限检查成功后，才移动**同一个文件**到正式路径；成功路径没有双份占用。后置 IO/rename 失败且设备关闭已验证时，在恢复期限内实际重读并认证候选文件目录、压缩块摘要和物理质量记录，返回 `recovery.kind=verified-full`，但 `ok=false`。`recovery.archiveByteVerified=true` 不是逐节点业务解码的证明，`archiveSemanticVerified=false`，`contextVerified=true`；质量是否达标仍由该候选的 `qualityTargetMet` 决定。如果设备/上下文关闭无法得到验证、候选已损坏或恢复校验失败，则返回 `quarantined-full`，不得自动登记为解。显式取消不继续恢复。
