# Windows CUDA worker

[接口与归档](PROTOCOL.md) · [输入 schema](input.schema.json) · [公开小夹具](small.json) · [来源与依赖](SOURCES.md)

worker 在 Windows x64 上通过驱动 API 构建和执行翻后训练图，可重新打开归档并读取逐手策略。训练需 NVIDIA CUDA 驱动与 NVML。原生牌力 DLL 需要支持 C++20 的 UCRT64 g++。默认 worker 使用 Python 3.11+ 标准库，归档读取和查询无需 GPU。可选 [DCFR 同构与 E6M9](PROTOCOL.md#可选-dcfr-训练布局) 路径在同构还原时使用 NumPy。

[GPU NodeLock](NODELOCK.md) 提供独立的完整三街约束训练入口，支持手工逐手锁、Study 生成的 EV 整行锁及固定参考权重的总频率约束。原 `worker.py solve` 仍按[无锁协议](PROTOCOL.md)运行。

以下是公开小局的 CPU 检查。构建只生成主机 DLL。硬件测试由 `RUN_CUDA=1` 显式启用。

~~~powershell
$env:RUN_CUDA = '0'
python -B cuda/worker/build.py
python -B cuda/worker/test_worker.py
python -B cuda/worker/test_reader_session.py
~~~

公开的宽范围硬件复现见 [W3](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/README.md#从源码复现)和 [W4](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md#从源码重测)。这些实验以独立启动器显式加载候选。查询接口见 [协议](PROTOCOL.md)。

## 运行时模块

| 模块 | 职责 |
| --- | --- |
| [worker.py](worker.py) | CLI 默认值、请求规划、检查点计划与停止、资源生命周期和原子提交。 |
| [game.py](game.py) | 冻结输入、合法行动与布局，以及 CLI、训练和档案共同使用的轮数上限。 |
| [training.py](training.py)、[discount.py](discount.py) | CUDA 图、设备轮次推进与折扣形式。 |
| [river_fast.py](river_fast.py)、[resident_layout.py](resident_layout.py) | 可选无抽水 G6、父节点传播、转河同构与显存预算。 |
| [export_fast.py](export_fast.py)、[native.cpp](native.cpp) | 有界物理策略导出、写入值域检查和可选复读。 |
| [audit.py](audit.py) | 主机牌力、策略段大小和写档前逐段校验。 |
| [reader.py](reader.py) | 档案尾部编码、只读完整性校验、查询和长会话。 |
| [driver.py](driver.py)、[monitor.py](monitor.py)、[build.py](build.py) | 驱动调用、资源监控和主机 DLL 构建。 |

`buildSha256` 按现有清单读取运行时 Python 源码、PTX 和主机 DLL 的字节。修改清单内的 Python 源码会生成新的构建摘要。既有档案重开仍以其 manifest 摘要为身份。
