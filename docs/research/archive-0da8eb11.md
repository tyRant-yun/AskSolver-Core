# Historical experiment archive / 历史实验归档 A

The exact published source is [Core 0da8eb11](https://github.com/tyRant-yun/AskSolver-Core/tree/0da8eb11242232ed79079d72a76e907e81355245), tree `df1f4c5f0401cabf35a0f82c9a4239a5d8fb5d01`. The [archive inventory](archive-0da8eb11.json) binds 92 original files to SHA-256 and byte counts. The source is the official 0.5.0 packaged Core pin, not a development branch. History remains intact; no archive was recompressed or regenerated.

归档目的是缩短当前主线的认知与验收范围，不是擦除历史实验。仅将完整保存在固定正式提交的历史工具和结果迁出当前工作树；若由现行验证直接加载，继续保留原路径及原始字节。

| Group | Decision / 取舍 | Previous evidence / 历史证据 |
| --- | --- | --- |
| ART8 G1–G6 | Retired experimental runners, not the production CUDA implementation. G6 reduced time versus G5 but 0/3 tests matched the external GPU times; cross-system clocks and judges differed. / 记录未能达到外部基准的原因，不将研究值标为产品性能。 | [G6 measured results](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/G6.md) |
| TTS W1–W4 | Retired old training/export paths, not current storage or solver code. W3 capped deep attempt, W4 neither passed the 30s first-query target and propagation timing did not establish speedup. / 保留原配对输入、计时边界和失败；不再次重复同类实验。 | [W4 first-query protocol](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/tts/w4/README.md) |

## Live dependencies intentionally retained / 仍然需要的依赖

- `benchmarks/tts/w4/results/measurements.json` is a fixture used by the current W5/W6 verification. `benchmarks/tts/w4/results/8h7d2c.json` is used by `study/test_stream_reader.py`. The archive index pins both original byte identities. Do not delete or relocate either merely because the experiment directory is otherwise retired.
- All 40 `benchmarks/profiling/` files remain. The current configuration and cold-run boundary test imports them through `benchmarks/framework/tts_run.py`; retiring those scripts without their framework and config closure would break a real CI test. Their future retirement requires a separately reviewed boundary.
- All ten `benchmarks/flop_pair/results/device/previous/` files remain. Current `benchmarks/flop_pair/review.py` authenticates the complete 197-file result inventory and invokes `device_probe.previous()` for its historical comparison. The first in-process DRAM counter attempt was rejected by residency checks; the [experiment report](../../benchmarks/flop_pair/REPORT.zh-CN.md) preserves the reason. Removing these inputs would weaken current reproducibility.
- Keep the independent solver correctness lock and public oracles, production Rust/CUDA/Study/NodeLock modules, and legacy reader compatibility. The [strategy-only ADR](../../study/ADR-STRATEGY-ONLY-PRODUCTION.md) explains why a new default writer is not a reason to delete old readers.

## Recover and authenticate / 恢复与核验

Clone the official repository and inspect a separate detached checkout at the pinned commit:

```sh
git worktree add --detach ../AskSolver-Core-archive-0da8eb11 0da8eb11242232ed79079d72a76e907e81355245
```

From the historical checkout, use the original research commands in its README and evidence scripts. This includes the historical ART8 offline verification and G2–G6 comparison scripts, and TTS fixed-stage checks; training still requires the original declared private ranges, local engine and compatible GPU setup. No private source is promised or redistributed.

From the current checkout, the catalog verifier checks archive references and live fixture digests. To independently recheck all original bytes and historical inventory (fetch the exact commit if absent):

```sh
python3 -B tools/research-index/check.py --verify-archive
```

The research workflow runs that byte-level check when the archive contract changes, rather than running superseded experimental code on every product change. Current study and solver correctness gates remain unchanged. A follow-up experiment must reference the archived decision and source before proposing a new algorithm, or explain why the original boundary does not apply.
