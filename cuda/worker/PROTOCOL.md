# riverline-cuda-worker/1

## 与 Poker Coach 的边界

对照 Poker Coach main `cced6cc` 的 `contracts/solver/{engine,general-postflop,study-bundle,gpu-execution}.ts`、`runtime/engines/{cuda-worker,independent-input}.ts` 和 `src/modules/analysis/real-domain.ts`。这是独立的 HU 翻牌起算、无抽水、无锁定、等有效后手、每街至多一次普通加注的 CFR+ profile。产品须显式选择此规则，旧 DCFR worker、schema 8/9 的规则和现有存档保持原义。不要把 worker 接入自动 CPU 回退入口，也不要把新算法标为 `gpu-cuda-dcfr`。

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
- 金额为整数 cbb，100 cbb 等于 1 bb。每街两个座位都必须指定首注与加注。每个字符串为空或由最多八个逗号分隔的尺寸组成。支持至多两位小数的底池百分比、显式 jam 或 all-in，加注另支持大于 1 的至多四位小数的 raise-to 倍数 x。上限为 1000% 或 10x。不支持锁牌、抽水、多次普通加注、@depth 或隐式补全菜单。
- 街初底池 P，当前该街最高投入 H。百分比 f 的目标为 H + round((P+2H)×f)，倍数 m 的目标为 round(H×m)，半分向上。应用剩余后手上限、最小首注和上次完整增量，按金额升序去重。跟平后剩余筹码 ≤ 1.5×(P+2H) 时额外开放 JAM。显式 JAM 独立于普通加注次数，短全下合法，面对全下只可弃跟。跟平全下仍展开到摊牌。
- 公共模板全部展开为合法物理转河，49×48 张有序公共牌，对相容私牌对按 45×44 计概率。发牌后只省去撞牌槽，不按权重、频率或历史合并。上限为翻牌模板 10,000 节点、每张转牌后续模板 250,000 节点和有符号 32 位索引范围。超限整单拒绝。

## 命令和退出

一个命令一个进程。除流式 serve 外，合法命令的 stdout 为一个 JSON 对象，公共字段为 `protocol`、`ok`。成功退出 0，处理失败退出 1，CLI 语法错误退出 2。缺失、截断的响应或异常进程退出均不得推断成功。

| 命令参数 | 响应要点 |
| --- | --- |
| `plan INPUT` | 输入摘要、组合数、节点数、双表、牌力、工作区、映射和描述符的字节预算。无 CUDA 调用。 |
| `preflight INPUT` | 追加 CUDA 设备 UUID、驱动 API、CUDA 与 NVML 空闲字节。admission 为 estimated 时没有占用承诺。 |
| `solve INPUT NEW.rlp [--rounds 256] [--cancel FILE]` | 在本进程重新预检和实际分配。返回 buildSha256、manifestSha256、gpu、memory、policyValidated、quality、totalSeconds 等。1 到 512 轮，固定跑满请求轮数。 |
| `open ARCHIVE.rlp [--manifest HASH]` | 校验尾部、输入、布局、长度、50 个策略段摘要和指定身份，返回存档摘要、大小和求解记录。 |
| `query ARCHIVE.rlp PATH_JSON [--start 0] [--manifest HASH]` | 同样完整校验并返回一页，路径为产品 TurnPath 的动作序号与发牌数组，根为 []。 |

`serve ARCHIVE.rlp --manifest HASH` 是可选的只读长会话。启动时必须以可信收据摘要校验全部策略段和布局；成功才输出一行带 `event:"ready"` 的 JSON。每行请求为 `{"id":"root-1","path":[],"start":0}`，按输入次序回复一行 `{"protocol":"riverline-cuda-worker/1","ok":true,"id":"root-1","page":{...}}`；查询字段与 `query` 相同。单条无效查询返回 `invalid-query`，不关闭会话；请求限 8 KiB（含换行），超长、截断、打开失败或档案元数据变化会返回无请求 ID 的终止错误并退出。关闭 stdin 正常结束。同一会话在同一个只读句柄上复用已校验的布局，不重扫策略段；Windows 会话期间拒绝对该文件的写入或删除共享。输入必须来自只写一次的可信存档目录，产品不得原地改写已打开的文件；切换存档时关闭旧会话。此命令不调用 CUDA，也不取代产品的摘要信任锚。

前三个命令可带 `--cap BYTES` 和 `--timeout SECONDS`。上限 10 GiB，默认 600 秒。实际训练只使用设备 0 的单一 primary context，检查 NVML 与 CUDA UUID 相符，在分配前后、训练后及读回后核对当前上下文。预算为 min(用户上限, NVML 空闲 − 512 MiB, CUDA 空闲 − 512 MiB)，其中保留 384 MiB 运行开销。只使用 cuMemAlloc，显存不足、分配失败、CUDA 错误、温度达到 83°C、PDH 本地覆盖不足或非本地超过初始化基线均退出。WDDM 按约 50 ms 采样，不能排除采样间瞬时驱逐。

产品创建取消标记文件或发送 Ctrl+C。每两轮、各读回段及各策略段校验之间检查取消及超时，单个驱动调用或数据段不能抢占。容量估算不足返回 `gpu-out-of-memory`，其余拒绝为 `rejected` 附 message，取消为 `cancelled`，超时为 `timeout`。不提供 CPU 训练路径。硬中断可留下随机名 .partial，读取器拒绝该扩展名。正常异常清理临时文件。策略文件刷新、释放 CUDA、重读全部策略、检查摘要和所有累计量、写尾部并 fsync、最后一次取消检查完成后，在同目录以 Windows 不覆盖 rename 提交。提交是完成边界。若进程恰在提交后未送达回执，产品须按中断处理并重新核验身份，不能只看文件存在。

## 存档和度量

`riverline-resident-policy/1` 依次存储翻牌段和 49 张转牌各自的完整后续段。每段小端 FP32，动作优先、手牌次之。翻牌按树后序布局，后续按模板前序先河后转，每个节点只存合法手牌。尾部为 UTF-8 JSON、其 32 字节 SHA-256、8 字节小端 JSON 长度及 ASCII `RLFP32V1`。JSON 绑定原始输入字符串、50 段 SHA-256、算法、资源和数据校验记录。另存的 manifestSha256 是信任锚。文件保存平均策略累计量，未保存可续训的后悔值。

`query` 返回决策、机会或终态。动作对象给出 kind 和适用的 toCbb、jam，序号从 0 开始。机会节点列出 deals。决策页按行动席返回最多 100 个连续原始组合，包括已被发牌阻挡的行。阻挡行 strategy 为 null，其余归一化，累计量全零时均匀。reach 是自身权重乘路径行动频率，compatibleMass 是未撞牌的对手到达质量。absoluteReach 另含公共发牌概率。可供产品读取三街策略，不包含 StudyBundle 要求的逐手 equity、actionEv 和对象索引，不能直接登记为 `riverline-hu-study/1`。

每段落盘后复读并比对 SHA-256，检查所有策略累计量为有限、非负且不超过轮次线性权重和。policyValidated 表示这些检查已通过。gpu 中的根 EV 和 BR 来自最后的 CUDA 检查点，单位为 bb。quality 固定为 not-evaluated，stopReason 为 iteration-limit。产品不能据此标记收敛达标。gpu.train_s 只含训练提交与同步，totalSeconds 从命令开始处理至成功提交，含准备、训练、GPU 检查、读回、归档与完整性校验，不含解释器启动及之后的重开。


## Optional river binary16 average bank (candidate)

`plan`, `preflight` and `solve` accept `--river-average binary16` to request
the measured river-only half-width accumulation mode. The default remains
`fp32`, with the existing 1–512 round envelope. The opt-in mode accepts 1–256
rounds. Flop and turn averages, regrets, traversal and arithmetic remain
FP32. River average slots in each turn bank use IEEE binary16, rounded
after each update. This is not a new algorithm or a convergence claim.

The optional response/manifest summary includes `averageStorage:
river-binary16/1`, `residentTableBytes`, `residentAverageBytes`,
`archiveAverageEncoding: little-endian-fp32`, and `maxAverageRounds`.
`fp32TableBytes` continues to describe the equivalent full FP32 table sizes,
not actual GPU residency in half-width mode. Admission uses the actual
mixed bank plus unchanged reserves. Archives retain the v1 FP32 byte layout
and checksums; on save the resident river bank is expanded in bounded CPU
chunks after training. This does not reduce archive size or create a
resumable checkpoint. No spill, CPU solve or silent change to precision.
The published wide comparison is in ../../benchmarks/resident_two.

Windows test: build with `python -B cuda/worker/build.py`, then run
`python -B cuda/worker/test_half_average.py`. The test exhausts positive
finite binary16 encodings, checks invalid encodings/bounds/layout, and
proves the round ceiling and device-table byte plan. With
`RUN_CUDA_HALF=1`, it also trains and reopens an eight-round 1×1 synthetic
pair, compares the river strategy/EV, and rejects corruption and inconsistent
mixed-bank metadata. This is hardware/protocol smoke only, not a new
wide-range validation or general quality gate.
