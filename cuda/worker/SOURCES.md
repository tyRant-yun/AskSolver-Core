# Source and dependency ledger

The starting point is [PR 15](https://github.com/tyRant-yun/riverline-solver/pull/15), merged as `2065cb196d8e1ed1653627a22572c5f05297a1d2`. The [compact menu source lock](../../benchmarks/compact_menu/source.json) records the SHA-256 identities of the earlier local research files. The table below covers every entry and the additional resident kernel. The worker loads human-readable PTX. The NVIDIA driver assembles it at load time. Experimental CUDA C++ sources and their provenance are listed below. No cubins, code-generation environment, local lab directory or external source checkout are needed.

| Locked research input | Disposition in this worker |
| --- | --- |
| `tile.ptx`, `fold.ptx`, `audit.ptx` | Checked against the source lock before import. The [kernels](kernels) directory contains their text with LF and a single final newline. They implement segmented showdown, fold and frozen BR. |
| `resident-river-traverse.ptx`, `resident-turn-traverse.ptx`, `resident-flop-fixed.ptx`, `resident-river-cfr-plus.ptx` | Same checked import from the locked Solver research snapshot. Trunk propagation, deal, reduction, counter and alternating update. |
| `fo10-stream-04/group.ptx` | SHA-256 `619c510c031cb1164d9cfa653dfb0ec6d25075a025ae93ecf5618fc83e2e94ae`. Specialized once with [the pinned transformation](../../benchmarks/resident_two/kernels.py). After trimming whitespace on ten empty lines and at EOF the result is now the source [packed.ptx](kernels/packed.ptx), SHA-256 `4cf9ccb2cb9d616fe34a4cb47481a7bd2226df4ad09371a1c1e745aa7d81326d`. The split argument is always zero. Both tables are FP32. |
| `driver_audit.py`, `gpu_river_resident.py`, `gpu_river_graph.py`, `gpu_river_cfr_plus.py` | The locked Driver API, allocation accounting and graph submission routines were extracted into [driver.py](driver.py). [training.py](training.py) adapts [resident.py](../../benchmarks/compact_menu/resident.py) with the [resident specialization](../../benchmarks/resident_two/bind.py) applied ahead of time. No source substitution or dynamic exec during build or solve. |
| `gpu_river_replay.py`, `river_research_snapshot.py`, `gpu_river_cfr_plus_oracle.py` | Removed the snapshot replay, old fixtures and checkpoint harness. The driver boundary uses ctypes directly. [audit.py](audit.py) generates rank tables and verifies the serialized FP32 banks. No CPU strategy traversal is linked. |
| `full-plan.cpp`, `labels.exe`, `wire.bin` | Replaced by [native.cpp](native.cpp). The rank function is computed from seven physical cards. The list offsets implement the original full-plan table ABI for both seats. The [query reader](reader.py) decodes live slots directly, without fixed widths, a half-precision codec or a reference policy. |
| `tests/oracle/exact.py` | The test uses the tracked [five-card oracle](../../tests/oracle/exact.py). No Python poker package. |
| Both `open10.frame` files, `nav5.json`, `new-turn-only.f32le` | No runtime references. Only the optional local regression converter in [fixtures.py](fixtures.py) accepts the digest-pinned non-monotone frame. It extracts the ranges and board and uses PR 15's published split-seat menus. No earlier actions, strategy or EV are read. The public generator uses SHA-256 ordering and independent per-combo weights. |

[game.py](game.py) derives the templates and packed layout from [shape.py](../../benchmarks/compact_menu/shape.py) and [rules.py](../../benchmarks/resident_two/rules.py). [monitor.py](monitor.py) adapts [guard.py](../../benchmarks/compact_menu/guard.py) and [watch.py](../../benchmarks/resident_two/watch.py). The query decoder follows the bank layout also used by the local Solver acceptance experiment `f772e8e`. The [native Rules](../../src/ir/mod.rs) supply fraction rounding, minimum and raise-to conventions. PR 15's matched-SPR JAM and one ordinary raise per street are an explicit separate profile. No native schema has been changed.

## Experimental sources

The fused showdown implementations are in `showdown.cu`, `showdown_w2.cu` and `showdown_w3.cu`. [The NVRTC build](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/emit.py) records the compiler and source procedure. The W4 propagation PTX was compiled from `propagate_w4.cu` with NVRTC 12.9.86. Its SHA-256 (616c823c28732d14c04ab2a82c32917fee183bfc0b22996147d34b4ba138cbda) matches the public differential record. The shipped PTX also supports the host-only graph test.

NumPy and the NVIDIA driver, NVRTC and CUPTI packages are external dependencies distributed under their respective licenses. Their binaries and headers are obtained separately. Source files adapted from this repository retain the provenance above.

The separate [GPU NodeLock entry point](NODELOCK.md) loads [nodelock.ptx](nodelock.ptx), generated from [nodelock.cu](nodelock.cu) with the same pinned NVRTC 12.9.86 settings. This kernel implements sparse policy updates and constrained best responses. Keeping it outside `kernels/` preserves the original worker's build hash.

## Optional DCFR storage

[Turn sharing](resident_layout.py) derives from [ART8 orbits](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/iso.py).
[Packed state](e6m9.py) derives from [ART8 E6M9](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/state.py) with
the production quadratic discount and pinned input digest. Neither imports benchmark code.
[Turn PTX](kernels/turn_iso.ptx) is the ASCII output of
[compile_source](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/profiling/emit.py) on
[iso.cu](https://github.com/tyRant-yun/AskSolver-Core/blob/0da8eb11242232ed79079d72a76e907e81355245/benchmarks/art8/iso.cu) with NVRTC 12.9.86 and the default options.

## Optional resident acceleration

[Unraked showdown](kernels/g6.cu) adapts the ART8 G3/G4 scans and G6
training fallback to the worker's physical pot convention. [Reach and
update](kernels/fused_reach.cu) adapts G2 parent distribution, G4 updates
and G5 source redirection, restores the production squared discount, and
adds physical river collection and turn synchronization. Both use 64 lanes.
[Runtime binding](river_fast.py) derives the fold variant from the bundled
fold PTX with checked substitutions. Benchmark launchers are not imported
by the worker.

To regenerate the two PTX files from the repository root on Windows, set
`NVRTC_BIN` to the directory containing the NVRTC 12.9.86 DLLs and run
the following Python code. PTX bytes, the new runtime modules and the
native export DLL participate in worker build identity.

~~~python
from pathlib import Path
import os
import sys

sys.path.insert(0, "benchmarks/profiling")
from emit import compile_source

for name in ("g6", "fused_reach"):
    path = Path("cuda/worker/kernels") / (name + ".cu")
    code = compile_source(path.read_text("ascii"), Path(os.environ["NVRTC_BIN"]).resolve())
    text = "\n".join(line.rstrip() for line in code.splitlines()).rstrip() + "\n"
    path.with_suffix(".ptx").write_bytes(text.encode("ascii"))
~~~
