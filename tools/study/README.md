# Study 离线查询

[Study S3 · Standard 默认存储与物理整树运行依赖](../../study/S3.md)。以下标准库说明适用于 S1、S2 与 S3 显式子树。

查询端需要 Python 3.11 或更新版本。分发时带上 `viewer.pyz`、单文件 Study 存档和生成时返回的外部清单摘要。接收端可在空目录中使用，仅依赖 Python 标准库，无需 NumPy、GPU、仓库或原始求解器策略档。存档输入和输出按其原有数据权限处理。

## 打包和打开

从仓库根目录打包。输出父目录须已存在，同名文件会保留。

```powershell
New-Item -ItemType Directory -Force target/study
python -B tools/study/pack.py target/study/viewer.pyz
```

以下示例在接收目录内运行。`DIGEST` 替换为生成端给出的摘要，`study.rls` 替换为实际存档文件名。路径相对于存档选定根节点。路径元素是从零计数的动作索引或发牌字符串，例如 `[0,"As"]`。

```powershell
python -I -S -B viewer.pyz study.rls DIGEST verify
python -I -S -B viewer.pyz study.rls DIGEST node --path '[]'
python -I -S -B viewer.pyz study.rls DIGEST page --path '[]' --seat 0 --start 0
```

`node` 查询节点，`page` 查询指定席位的手牌页。`start` 是该席位从零计数的手牌偏移。若根节点不可用于所需查询，传入存档中的合法路径。持续查询用 `python -I -S -B viewer.pyz study.rls DIGEST serve`。启动行是 `{"ready":true}`，每条 stdin 请求占一行，stdout 逐行返回结果对象或 `{"error":"..."}`，关闭 stdin 结束。请求示例：

```jsonl
{"op":"node","path":[]}
{"op":"page","path":[],"seat":0,"start":0}
```

## 隔离查询验收和计时

从仓库根目录运行下列命令，传入已经生成的 zipapp 和存档。脚本把 zipapp 复制进一个新建的临时目录，以该目录为工作目录，用同一个 Python 加 `-I -S -B` 启动查看器。存档通过绝对路径以原地只读方式打开。

```powershell
python -B tools/study/bench.py target/study/viewer.pyz study.rls DIGEST
python -B tools/study/bench.py target/study/viewer.pyz study.rls DIGEST --paths-file paths.json --seed 19 --cold-runs 10 --page-runs 200 --timeout 60
```

默认使用决策根 `[]`。可重复传 `--path` 或提供 UTF-8 JSON 文件，例如 `[[],[0],[1]]`。所有路径都必须指向实际存档中的决策节点。脚本用第一个路径做首查，并在同一个服务进程内按种子打乱路径、席位和页偏移的组合。默认从各席第一手开始，可重复传 `--start` 指定偏移，例如 `--start 0 --start 100`。偏移超出该席手牌数时会返回空页。若要覆盖全部组合，`--page-runs` 至少取路径数 × 2 × 偏移数。

- `cold_node` 默认采样 5 次。每次单独启动进程，墙钟从启动前到退出并解析首条查询结果。这里的冷启动指新进程，操作系统文件缓存可跨样本复用。
- `session_page` 默认采样 100 次。服务发出 ready 后开始计时。单页耗时涵盖请求写入、回复读取和 JSON 解析。吞吐量使用整个串行分页批次的墙钟，排除服务启动和退出。
- 两组都报告样本数、以毫秒计的中位数 p50 和按最近秩计算的 p95。默认 30 秒时限分别适用于每次冷启动、服务就绪、每次分页和服务退出。超时、提前退出、无效 JSON 或查看器返回错误都会使命令非零退出。完整存档校验使用单独的 `verify` 命令。

节点与分页的字段和单位见 [Study v1 契约](../../study/CONTRACT.md)。

### 跨牌面与便携预览

`aggregate` 的第一份样本来自主命令，后面的 `--sample` 可重复，依次提供文件、摘要、路径和外部权重。按同一配置、同一行动线和同一单位对照。外部权重应包含进入分析窗口的概率，程序再乘以窗口内路径到达率，见[报告口径](../../study/REPORTS.md)。

```powershell
python -I -S -B viewer.pyz first.rls DIGEST aggregate --path '[1]' --weight 2 --sample second.rls OTHER_DIGEST '[1]' 1
python -B tools/study/export_html.py first.rls DIGEST report.html --other alternative.rls ALTERNATIVE_DIGEST
```

第二条命令在生产端执行，导出可直接打开的单文件 HTML。对比必须同局同树。文件包含双席范围和策略，继承原档的隐私要求。
