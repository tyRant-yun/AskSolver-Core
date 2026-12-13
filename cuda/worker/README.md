# Windows CUDA 三街 worker

在仓库根目录用 Windows x64、Python 3.11+ 标准库、UCRT64 g++ 及带 NVML 的 NVIDIA 驱动运行。实测版本见[验收](EVIDENCE.md)。无 nvcc、Python 包、Rust 构建、历史输出或本机范围依赖。只生成一个本地 DLL。训练和最终 GPU 检查点使用 CUDA，CPU 负责准备牌力、读档和存档完整性校验。

- [冻结输入结构](input.schema.json) · [接口与存档](PROTOCOL.md) · [依赖去向](SOURCES.md)
- [公开夹具生成器](fixtures.py) · [2 x 3](small.json) · [规则与故障测试](test_worker.py) · [验收程序](accept.py)

## 复跑

以下使用 PowerShell 7 和新的输出名。请给两个大档及中间文件留出至少 9 GiB 磁盘。每次只运行一个训练进程。无需在研究目录准备任何文件。

```powershell
$w = 'cuda/worker'
python -B "$w/build.py"
python -B "$w/test_worker.py"
python -B "$w/fixtures.py" target/public.json
python -B "$w/worker.py" plan target/public.json
python -B "$w/worker.py" preflight target/public.json
python -B "$w/worker.py" solve target/public.json target/public.rlp --rounds 256 --cancel target/public.cancel | Tee-Object -FilePath target/public-result.json
if ($LASTEXITCODE -ne 0) { throw 'solve failed' }
python -B "$w/accept.py" target/public.rlp target/public-result.json
python -B "$w/worker.py" open target/public.rlp
$path = '[{"kind":"action","index":1},{"kind":"action","index":1},{"kind":"deal","card":"Qh"},{"kind":"action","index":0},{"kind":"action","index":0},{"kind":"deal","card":"Jc"}]'
python -B "$w/worker.py" query target/public.rlp $path --start 100
```

`accept.py` 专用于两个验收局面，重新打开全档、匹配收据、检查资源和树结构、验证三街路径。其他局面直接用 `open` 与 `query`。研究基准的完整权重没有公开。持有原始、摘要相符的 PR #15 frame 时，在公开局面之前加跑下面的命令。环境变量只供转换器定位用户提供的文件。

```powershell
python -B "$w/fixtures.py" target/private.json --local-frame $env:RIVERLINE_PR15_FRAME
python -B "$w/worker.py" solve target/private.json target/pr15.rlp | Tee-Object -FilePath target/pr15.json
if ($LASTEXITCODE -ne 0) { throw 'regression failed' }
python -B "$w/accept.py" target/pr15.rlp target/pr15.json
```

公开小范围故障测试会启动自己的短任务并中止其中一个子进程。使用独立临时目录，覆盖显存拒绝、取消、强制终止、覆盖保护、摘要不符、策略损坏和截断。

```powershell
$env:RUN_CUDA = '1'
python -B "$w/test_worker.py"
Remove-Item Env:RUN_CUDA
```

工作目录只需保留仓库中的 `cuda/worker` 即可构建和求解。运行单元测试还需要 `tests/oracle/exact.py`。新机器先将 UCRT64 的 bin 放到 PATH，确认 `g++ --version` 可用。重开和路径查询只需 Python 和 worker 源码，无需 DLL 或 GPU。读档每次完整校验，交互产品使用 `worker.py serve ARCHIVE.rlp --manifest HASH`，打开时校验一次，再通过标准输入逐行发送路径或分页请求。协议见 [PROTOCOL.md](PROTOCOL.md)。
