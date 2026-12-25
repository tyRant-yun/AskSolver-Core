# Compact CPU Study candidate

This opt-in Windows x64 adapter runs a single job. It is independent of product dispatch.
See [training and capacity](COMPACT.md), [common Study reports](../../study/REPORTS.md)
and the [synthetic cross-street fixture](../../study/test_compact.py).

## Reproduce

Use a clean trusted checkout, Rust 1.85.1 or newer, Python 3.11+, NumPy, zstandard and g++ with C++20.
The producer builds the existing host evaluator. Keep its cache and the interpreter in a
trusted installation. Run the following from the repository root in PowerShell.

```powershell
$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = git rev-parse HEAD
cargo build --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu --bin compact-cpu
$env:COMPACT_STUDY_EXE = (Resolve-Path src/cpu/target/release/compact-cpu.exe).Path
python -B -m unittest study.test_compact
python -B -m study.candidate seal $env:COMPACT_STUDY_EXE target/manifest.json --request-id seal
python -B tools/study/pack.py target/view.pyz --physical
```

Record the printed pin outside the candidate directory. Rebuilding requires a new pin.
Seal only trusted builds. The manifest binds the EXE, embedded native revision, adapter
files and evaluator. The package, Python runtime, compiler and read-only installation
must be trusted separately. The native revision is a build declaration, never proof of
source equivalence. Pin the adapter checkout separately when distributing it.

## Product migration to compact-study/2

Use one adapter for all starts. Keep the old executable and adapter together for
existing v1 callers. A v1 manifest cannot authenticate this protocol. The native
probe is `compact-cpu --describe-v2`. The supported launcher is
`python -B -m study.candidate`. Supply the pin from a trusted installation.
Use a new output path for every distinct job. Never infer support from a filename.

The frame is ASCII, LF terminated, at most 256 KiB. Lines are
`riverline-current/2`, comma-separated physical board, pot, effective stack,
minimum bet (positive integer cbb, 100 cbb per bb), OOP combos, IP combos and
one recipe per **remaining** street in order. Use positive weights and remove
only combos blocked by the supplied board before submission. Root paid is zero
relative to this spot. An empty path is the current decision. No previous street
or action is generated. The adapter also accepts the old three-menu flop frame.
Internal unused recipe positions are marked absent and never compiled.

Recipes are `raiseCap/betOOP/betIP/raiseOOP/raiseIP`. A dash means empty,
10000 is pot, 25000x raises to 2.5 times the previous wager, @1: restricts a
raise to the first raise depth, jam is a raise option. Use a legal bet size
that caps at effective stack to open all-in. Existing rounding, minimum raise,
deduplication and legal sizes apply. Caps 0–4, at most eight items per menu.
Use physical cards, not a suit abstraction. Turn enumerates 48 possible public
rivers with 44 live outcomes per compatible pair. River uses one active worker.

Run this complete synthetic example in a fresh target directory after sealing.
Set TRUSTED_PIN to the seal digest. Retain the result receipts separately.

```python
import json, os, subprocess, sys
from pathlib import Path

worker = os.environ["COMPACT_STUDY_EXE"]
pin = os.environ["TRUSTED_PIN"]
recipes = ["2/-/5000/@1:20000x/@2:jam", "0/3300/-/-/-", "0/-/5000/-/-"]
for i, board in enumerate(["Jh,9d,2d", "Jh,9d,2d,3c", "Jh,9d,2d,3c,4d"]):
    frame = "\n".join(["riverline-current/2", board, "200", "900", "1",
                       "AdKc:0.5,AdKs:0.5,7h7d:0.7",
                       "AdKc:0.3,AdKs:0.3,AcQc:0.9,AsQs:0.9,9hTd:1",
                       *recipes[i:], ""]).encode("ascii")
    dest = Path(f"target/example-{i}.rls")
    for op in ("describe", "plan", "run"):
        cmd = [sys.executable, "-B", "-m", "study.candidate", op, worker,
               "target/manifest.json", "--pin", pin, "--request-id", f"{op}-{i}",
               "--output", dest, "--bits", "16", "--threads", "2",
               "--rounds", "100", "--target", "1", "--interval", "10",
               "--mode", "compact", "--time-ms", "60000", "--cancel-file", f"{dest}.stop"]
        process = subprocess.run(cmd, input=frame, stdout=subprocess.PIPE)
        last = json.loads(process.stdout.splitlines()[-1])
        if process.returncode or (op == "plan" and not last["result"]["canComplete"]):
            raise RuntimeError(last)
    result = last["result"]
    with dest.with_suffix(".json").open("x") as fp:
        json.dump(result, fp)
    for query in ("verify", "range", "evaluate"):
        subprocess.run([sys.executable, "-B", "target/view.pyz", dest,
                        result["manifestSha256"], query], check=True)
```

## Process, resource and reader contracts

* Read one JSON event per stdout line, keep stderr separate and correlate by
  requestId. handshake, planning, native, preflight, resources, allocate,
  iteration, quality, solver, evaluate, write and publish describe actual
  boundaries. Only audited runs emit verify and replay. Some repeat. elapsedMs is launcher wall time.
  Consume continuously. Only saved plus successful exit commits the receipt.
  failed or cancelled is terminal. A missing terminal result is a launcher
  failure. Create the job-specific cancel file for cooperative cancellation at
  event and bank boundaries. The wrapper terminates a running child and
  discards private scratch. There is no rollback after atomic publication.
* Plan uses the actual IR, topology witness and physical combo widths. Read
  canComplete, blocked, checks, native, estimatedBytes, temporaryPeakBytes and
  library together. Memory is a phase estimate, sampled again before training
  and save. --memory auto uses free physical and commit headroom. A numeric
  value is MiB. --archive-bytes is optional. --library and --library-bytes
  define the persistent root and aggregate quota (default output parent and
  50 GiB). Capacity targets in [S3](../../study/S3.md) are informational.
  Size and free space can change. Limit errors must preserve existing files.
* --threads is bounded by hardware and 64. --rounds is 1–1000. --time-ms
  bounds the training loop, not verification or persistence. Zero disables
  time or target stopping. --target is half NashConv in cbb, checked at
  --interval. Target zero skips periodic checks but still evaluates the final
  state exactly. The pinned research adapter supports the explicit
  [adaptive research profile](COMPACT.md#quality-cadence-bounded-native-experiment)
  with --quality-cadence adaptive-v1 --quality-max-gap N and positive target.
  It authenticates the capability and verifies the actual checked-round
  trace. This is not a product default. Distinguish provenance.stop, targetMet,
  solverTargetMet and
  experimentalPrecision. --bits 8 is experimental, 16 default, 32 optional.
  --mode compact (default), standard and full only change storage.
* By default the worker freezes a private physical FP32 policy after its
  solver evaluation. No separate native physical replay, post-write block
  scan or decoded-policy audit runs. The receipt has audited=false,
  quality=null and maxRootErrorCbb=null. The provenance scoreSource is
  training. It describes the solver's stopping check. A stored quantized
  strategy can have a different score. The Full flop encoder computes
  encodingQuality from its input while producing the display planes.
  This field does not attest a subsequent read of the archive.
* Pass --native-export explicitly on both plan and run to use the packed
  physical freeze transport supported by the pinned native worker. The
  archive format and decoded policy do not change; temporary spool bytes
  and decode headroom differ. This opt-in composes with either cadence.
  A worker that does not advertise an explicitly requested capability
  is rejected, not silently downgraded.
* Pass --audit on both plan and run for the independent checks. On flop
  starts this also enables native physical replay. The writer reopens the
  temporary archive and checks every block before audit_inputs compares
  support, report planes, EV and best responses with the freeze. Only
  successful audited jobs have audited=true and populated quality and
  maxRootErrorCbb. The same native executable supports both paths. Reseal
  the adapter after the update, including study/parallel_full.py.
* The plan reports encoderWorkers, saveBytes and auditBytes. The default
  Full flop path consumes each native bank once, hashing the consumed bytes,
  and uses up to eight threads within the requested thread count and host
  memory estimate. Storage modes retain their existing wire formats.
  Raw training values are centred cbb. Replay quality is centred bb.
  Display EV includes half the initial pot. Preserve nulls and exact zeros.
* Open with the independent physical viewer plus archive and trusted digest.
  Use serve for JSON lines, zero-based action indices and card strings in path.
  meta, node, range, inspect, hand, page, chance, blockers, contributions,
  evaluate and verify share one reader. range gives sparse 169-class groups
  and physical rows. contributions walks up to 50,000 public nodes by default.
  evaluate traverses the decoded policy, including best responses. verify
  authenticates bytes. Keep expensive queries off the interactive queue.
  S1/S2 and older S3 remain readable. Never relabel legacy files.
* No guarded-job compatibility, NodeLock, checkpoint resume, automatic backend
  selection or installer. Retire the previous CPU launcher only after product
  integration tests, historical archive checks and rollback testing on a clean
  installed build. Preserve legacy readers.
