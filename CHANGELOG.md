# Change history · 变更记录

## R1 · Unreleased / 未发布

- Paired homepages cover supported solvers, runnable examples, published W4 measurements and experimental results. [Research](research/README.md) adds W5 and W6 with offline checks.
- [Launch settings](configs/tts-v1.json) are versioned separately from historical validation. W3 and W4 share host orchestration. The Windows worker shares schedule and archive checks across entry points.
- The default algorithm, physical game rules, published W4 results and independent correctness gate remain the compatibility baseline.

- 中英文首页统一介绍求解器能力、最小示例、W4 公开计时与研究边界。[研究目录](research/README.md)增加 W5/W6 数据与离线核验。
- [实验配置](configs/tts-v1.json)独立版本化，W3 与 W4 共用主机调度，Windows worker 统一训练轮次与归档检查。
- 保留默认算法、游戏规则、W4 公开结果与独立正确性门禁。

## W1–W4 · Published baseline / 发布基线

[PR #18](https://github.com/tyRant-yun/riverline-solver/pull/18) · [Frozen source / 固定源码](https://github.com/tyRant-yun/riverline-solver/tree/6641b6186a31a0c5e12037615836cd4935eb2230) · [Measurements / 实测](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/STAGE.md)

Use the frozen source for historical launcher fingerprints. Use the [catalog](docs/research/catalog.json) to find earlier experiments, inputs and limits.

重现历史启动器指纹请使用固定源码。更早的研究、输入与适用条件见[实验目录](docs/research/catalog.json)。
