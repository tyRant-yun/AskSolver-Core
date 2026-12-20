# Windows CUDA worker

[接口与归档](PROTOCOL.md) · [输入 schema](input.schema.json) · [公开小夹具](small.json) · [来源与依赖](SOURCES.md)

worker 在 Windows x64 上通过驱动 API 构建和执行翻后训练图，可重新打开归档并读取逐手策略。训练需 NVIDIA CUDA 驱动与 NVML。原生牌力 DLL 需要支持 C++20 的 UCRT64 g++。worker 使用 Python 3.11+ 标准库，归档读取和查询无需 GPU。

以下是公开小局的 CPU 检查。构建只生成主机 DLL。硬件测试由 `RUN_CUDA=1` 显式启用。

~~~powershell
$env:RUN_CUDA = '0'
python -B cuda/worker/build.py
python -B cuda/worker/test_worker.py
python -B cuda/worker/test_reader_session.py
~~~

公开的宽范围硬件复现见 [W3](../../benchmarks/tts/README.md#从源码复现)和 [W4](../../benchmarks/tts/w4/README.md#从源码重测)。这些实验以独立启动器显式加载候选。查询接口见 [协议](PROTOCOL.md)。
