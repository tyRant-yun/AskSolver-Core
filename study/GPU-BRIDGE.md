# 从 Study 生成 GPU 锁请求

[桥接命令](gpu_bridge.py) 在 CPU 上从已验证的固定策略 Study 生成
`riverline-gpu-locks/1` 文件。需要 Python 3.11+ 和 NumPy。它按路径读取
[双席报告](CONTRACT.md)，无需遍历整棵树或启动 GPU。

```text
python -B -m study.gpu_bridge ARCHIVE DIGEST RULES.json OUTPUT.json
```

## 从导入到检查

在仓库根目录执行。下例假定已有以 [river.json](examples/river.json)
为输入的 worker 策略档 `target/base.rlp`，以及对应的求解回执
`target/base.json`。在转牌 9♠、河牌 4♣、前两街过牌的窗口内，
[示例规则](examples/overfold.json) 把面对河牌下注时的弃牌率提高 10 个百分点。
所选路径须有联合到达，目标频率须可行。

```powershell
$rlp = 'target/base.rlp'
$receipt = Get-Content -Raw target/base.json | ConvertFrom-Json
$stem = "target/bridge-$([guid]::NewGuid().ToString('N'))"
$ref = python -B -m study.build "$stem.study" --rlp $rlp --manifest $receipt.manifestSha256 --prefix '[0,0,"9s",0,0,"4c"]' | ConvertFrom-Json
python -B -m study.gpu_bridge "$stem.study" $ref.manifestSha256 study/examples/overfold.json "$stem.locks.json"
python -B cuda/worker/lock_worker.py plan study/examples/river.json --locks "$stem.locks.json" --reference $rlp
```

最后一步由 [worker](../cuda/worker/lock_worker.py) 在 CPU 上核对输入、
参考策略、决策与锁定目标。频率锁需要 `--reference`。计划检查通过只表示
该请求可供后续求解，显存准入、训练、收敛和重开查询需要另行验证。

## 路径和来源

- `DIGEST` 取自 **Study** 的可信清单回执。[读取器](store.py) 校验清单并按需
  校验所读数据块。桥接使用 `meta.provenance` 中的 `inputSha256` 和
  `manifestSha256`，分别写入输出的 `inputSha256` 和
  `referenceManifestSha256`。前者绑定 worker 输入文件的原始字节，重新排版
  JSON 也会改变摘要。后者绑定导入的 **RLP**，应将同一份 RLP 传给 worker。
- S1 使用 [RLP 固定策略导入](build.py)。从规格生成、在 Study 内重新训练或
  应用过约束的结果不能充当这个参考。规则路径相对 Study 根，桥接把
  `provenance.prefix` 放在路径前。上例中 `[1]` 成为
  `[0,0,"9s",0,0,"4c",1]`。[S2 全树](stream.py) 前缀为空，对同一决策应在
  规则里直接写完整路径。
- 每个决策先恢复翻牌根路径，保留原报告的其他字段及两席全部实体手牌，
  包括被阻断和零质量的行。随后直接调用 [locks](locks.py)，由它计算
  `reportSha256`。该摘要覆盖完整报告，分页标记和额外展示字段不参与计算。
  窗口和全树的报告身份、到达口径或数值精度可能不同。

## 规则和输出

沿用 [S1 规则](LOCKS.md)，一次传入非空 JSON 数组，按原顺序生成 `requests`。

| 规则 | 输出请求 | 含义 |
| --- | --- | --- |
| `manual` | `manual` | 按实体手牌和动作名固定全部或部分概率 |
| `ev` | `plan` | 依动作 EV 分配频率变化，固定合法手牌的完整策略 |
| `aggregate` | `aggregate` | 约束按参考联合质量加权的频率，保留逐手分配自由 |

每个决策限一条规则。`aggregate` 会冻结该席祖先决策，不能再给这些祖先
单独设锁。锁文件最多 1,024 个请求、16 MiB，路径最多 24 步。输出只允许
新文件，可能含逐手策略，应按原始策略档的共享范围保管。

运行 `python -B -m unittest study.test_gpu_bridge` 复核
[CPU 用例](test_gpu_bridge.py)。
