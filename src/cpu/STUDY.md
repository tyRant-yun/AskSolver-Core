# Compact CPU Study candidate

This opt-in Windows x64 adapter runs a single job. It is independent of product dispatch.
See [training and capacity](COMPACT.md), [common Study reports](../../study/REPORTS.md)
and the [synthetic cross-street fixture](../../study/test_compact.py).

## Reproduce

Use a clean trusted checkout, Rust 1.85.1 or newer, Python 3.11+, NumPy and g++ with C++20.
The producer builds the existing host evaluator. Keep its cache and the interpreter in a
trusted installation. Run the following from the repository root in PowerShell.

```powershell
$env:RIVERLINE_INDEPENDENT_SOURCE_COMMIT = git rev-parse HEAD
cargo build --manifest-path src/cpu/Cargo.toml --offline --locked --release --features compact-cpu --bin compact-cpu
$env:COMPACT_STUDY_EXE = (Resolve-Path src/cpu/target/release/compact-cpu.exe).Path
python -B -m unittest study.test_compact
python -B -m study.candidate seal $env:COMPACT_STUDY_EXE target/manifest.json --request-id seal
python -B tools/study/pack.py target/view.pyz
```

Record the printed pin outside the candidate directory. Rebuilding requires a new pin.
Seal only trusted builds. The manifest binds the EXE, embedded native revision, adapter
files and evaluator. The package, Python runtime, compiler and read-only installation
must be trusted separately. The native revision is a build declaration, never proof of
source equivalence. Pin the adapter checkout separately when distributing it.

Example caller in Python, with a private LF-terminated capacity frame. Keep stderr
separate. Supply the trusted digest through the environment and use fresh output paths.

```python
import json, os, subprocess, sys
from pathlib import Path
worker = os.environ["COMPACT_STUDY_EXE"]
pin = os.environ["TRUSTED_PIN"]
for op in ("describe", "plan", "run"):
    with open("input.frame", "rb") as frame:
        cmd = [sys.executable, "-B", "-m", "study.candidate", op, worker,
               "target/manifest.json", "--pin", pin, "--request-id", op+"-1",
               "--output", "target/result.rls", "--bits", "16", "--threads", "2",
               "--rounds", "200", "--target", "1", "--interval", "10",
               "--time-ms", "60000", "--cancel-file", "target/job.cancel"]
        result = subprocess.run(cmd, stdin=frame, stdout=subprocess.PIPE, check=True)
        last = json.loads(result.stdout.splitlines()[-1])
        if op == "plan" and not last["result"]["canComplete"]:
            raise RuntimeError(last["result"]["checks"] if "checks" in last["result"] else last)
receipt = last["result"]
with open("target/receipt.json", "x") as fp:
    json.dump(receipt, fp)
subprocess.run([sys.executable, "-I", "-S", "-B", "target/view.pyz", "target/result.rls",
                receipt["manifestSha256"], "inspect", "--path", "[0,0]"], check=True)
```

The default **reference** file ceiling is 1 GiB. Its conservative bound can reject
compressible jobs. A reviewed research run can explicitly set `--archive-bytes`.
This does not change any common archive quota. For large jobs prefer the shared writer
when available. The examples do not change installed defaults.

## Process contract

* `compact-study/1` is JSON lines on stdout. Every event includes protocol, requestId and
  stage. Monitor handshake, native census, preflight, resources, solver, iteration, quality,
  write, verify, publish, saved or failed. A plan returning successfully can have
  `canComplete=false`. Only a saved event carries a new archive receipt.
* Native child argv is `study-v1 bits threads rounds memory iso|full time_ms target_cbb interval physical`.
  It accepts only the guarded [capacity frame](flop_capacity_stdin.rs) on stdin.
  A zero-round job only plans and emits the ordered witness. The adapter requires
  physical=1 and runs in a new empty job directory. Exit closes training state before
  host evaluation. Native-only diagnostics are outside the product launcher.
* Use 1–1000 rounds. Zero time or quality target disables that stop. Check target
  at each interval and the last requested round, and time after each complete round
  including checks. An overdue round can overshoot. Audit, freeze and archive time
  are outside the timer. An iteration is not a quality check. The final receipt
  distinguishes the native stop condition from independent physical half NashConv.
  Never join separate runs as continuation. A future checkpoint needs regrets,
  averages, scales, discount index, layout identity and its own budget.
* Create a unique per-job cancel marker to stop at the next event. Long native replay,
  hashing and one bank of work can delay acknowledgement. Ctrl+C unwinds the adapter
  and terminates a live child. A forced OS crash may leave an orphan staging folder.
  Publication uses a same-volume exclusive rename or link and preserves prior results.
  Refusals include pin, protocol, unsupported mode/template, memory, disk, archive,
  input, worker, numerical, verification, already-exists and cancelled. Invalid CLI
  syntax can exit before a session starts.
* Native v2 admission uses two memory samples and the user MiB cap. The adapter adds
  a controller reserve, a template allowance, physical row maps, FP64 replay, one
  input bank and output planes, finite masks, host scorer tables, a bounded compression
  queue, block index, 32 MiB reader cache, temporary policy and destination disk.
  Training and export use the larger of verification and restoration scratch.
  The solver and evaluator are mutually exclusive. Plan memory is an engineering
  estimate. Only the native process has a Job Object ceiling. The plan rechecks
  available resources at training and save. File publication and finite-value
  validation remain fallible. See [capacity arithmetic](../../study/candidate.py).

## Frozen policy and public tree

`physical-average/1` is transient. Never persist the spool as a study or checkpoint.
The channel is a seekable private file, allowing validation without a second solve.
Each FP32 little-endian slot is a raw DCFR average weight. The single positive scale
per decision cancels on normalization. Integer banks widen exactly. Sum per live hand
in FP64 and divide for every positive sum, including tiny weights. An all-zero sum
uses a uniform row. Forced actions have value one. Loss from training quantization
precedes this contract.

* Rank order 2 through A, suits cdhs, each hand sorted, then pairs sorted lexicographically.
  Exclude dead cards from the spool. Invert canonical river and turn suit exchanges
  in that order. Repeat distinct histories even if contributions match.
* Flop rows are postorder. Follow with 49 turns in physical deck order. For each
  turn, process river decisions in template preorder, 48 physical rivers per turn
  chance node, then turn decisions in preorder. Each row is action-major with live
  actor hands contiguous. Table lengths follow the common Tree layouts. Only the
  current turn needs permutation tables.
* The explicit recipe `riverline-study-streets/1` uses the original three street
  strings with integer cap, bet basis points and depth-tagged raises. It never adds
  an implicit jam. The ordered witness enumerates the flop followed by one complete
  turn template. Decision rows contain actor, street pot and moves (-2 fold, -1 call,
  0 check, otherwise total committed on this street). Fold rows contain folding seat
  and matched pot. Chance and showdown rows contain matched pot. All are integer cbb.
  The reader checks the recipe and builds the common Tree. The producer compares every
  witness line, node count and bank size. Existing template limits still apply.
* `study.compact.source(frame, folder, provenance)` yields the common game, tree,
  metadata, flop prefix and a pull iterator of groups 1–49 then 0. Each group provides
  values [nodes, EV/EQ, OOP then IP], raw strategy and action EV. Consume a group
  before requesting another. The spool is hashed before and after evaluation.
  Pin input, witness and frozen SHA-256 when reusing an existing job. The reference
  adapter checks all three plane hashes for every group after writing and verifies
  centred root EV against independent replay. Keep the receipt outside the archive.

## Compatibility

| Boundary | Support |
|---|---|
| Original S1 and resident S2 | Existing reader paths retained. No relabelling, migration or training dependency. |
| Explicit street S2 | This reader or newer required. A legacy resident-only reader rejects the new game version. |
| Shared S3 | Optional `study.compact.save_shared(..., mode=..., budget=...)` calls the common `riverline-study/3` save_banks API. Requires the shared writer, matching reader dispatch and dependencies. Missing support fails closed. No S3 codec or quotas in this branch. |
| Reader operations | node, hand, range, chance, page, inspect, verify, serve. Use zero-based action indices and physical card strings. Range supplies class groups and weighted EQ/EV curves. Inspect supplements each page with stack, conditional share, reach state, excluded opponent weight and per-action EV contribution. It does not compute causal removal effects, a full future-pot decomposition or UI graphics. |
| Units and absence | 100 cbb = 1 bb. Display EV and stack in bb. Root centred EV in cbb equals display EV × 100 less half the initial pot. Frequencies and equity are fractions. Multiply by 100 for percent. Null means unavailable or inapplicable. Blocked, zero reach and opponent conflict have explicit status. Live numeric zero is retained. |
| Product schema | No riverline-parallel-launch/1 or riverline-independent-review-launch/1 identity. No automatic profile or installRoot. Explicit interpreter, exe, manifest and output directory instead. Native sourceCommit and manifest digest are pinned but the schema and guarded-job-stdin/1 event stream differ. No automatic fallback. |
| Product switch | Requires a versioned launcher, isolated workspace, job lifecycle and receipt translation, compatible viewer, browser acceptance and rollback validation. No packaging, UI change, NodeLock or resume in this candidate. |
