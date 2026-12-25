# Three-action Compact CPU opponent-reach fusion

This isolated benchmark compares the old two-pass normalization/reach
multiplication with the fused loop. Compile both actual source versions at
generic x86-64 O3, prepare identical deterministic signed or unsigned rows,
confirm bit-for-bit outputs, then measure seven paired batches of 5000
calls, alternating pair order. No poker solve, archive, worker fleet or
device-specific instructions are used.

```powershell
New-Item -ItemType Directory -Force target/policy-fusion | Out-Null
git show 9e53893bb3125102243153034b552bce33aaff8f:src/cpu/compact/bank.rs | Set-Content -Encoding utf8 target/policy-fusion/old-bank.rs
Copy-Item benchmarks/compact_policy_fusion/probe.rs target/policy-fusion/bank_probe.rs
rustc -C opt-level=3 -C target-cpu=x86-64 --edition 2021 target/policy-fusion/bank_probe.rs -o target/policy-fusion/bank_probe.exe
& target/policy-fusion/bank_probe.exe
```

The baseline bank blob is unchanged in the later cadence-only candidate, so the published base commit is a stable comparison source.

The public synthetic widths include a common mid-width row and maximum
physical-combo stress; the test contains negative/all-zero/mixed row
weights and zero/positive reaches. One Windows x64 development-host
observation with Rust 1.99 gave these median batch **milliseconds**:

| Encoding | Bank | Width | Baseline | Fused | Baseline/fused |
|---|---|---:|---:|---:|---:|
| Packed16 | regrets | 381 | 1.269 | 1.091 | 1.163 |
| Packed16 | average | 381 | 1.017 | 0.868 | 1.171 |
| FP32 | regrets | 381 | 0.887 | 0.802 | 1.105 |
| Packed16 | regrets | 515 | 1.675 | 1.490 | 1.124 |
| Packed16 | average | 515 | 1.332 | 1.190 | 1.120 |
| FP32 | regrets | 515 | 1.224 | 1.086 | 1.127 |
| Packed16 | regrets | 1176 | 3.566 | 3.314 | 1.076 |
| Packed16 | average | 1176 | 2.936 | 2.728 | 1.076 |
| FP32 | regrets | 1176 | 2.855 | 2.552 | 1.118 |

The variant removes one full reread and rewrite of three output rows
but retains the same normalization and following FP32 multiplication.
The microbenchmark is local and cache-hot. These ratios **are not**
solver-level, memory-bandwidth, or time-to-target gains. Real trees
visit many other arities and workflows; repeat matched full-path
measurements before product performance claims.

Exact correctness checks: six packed8/packed16/FP32 regret/average
row variants compare each output's bits against the old two-pass
formula, including zero/negative/mixed cases. The existing public
3x5 river fixture's 30-round native freeze also retains identical
SHA256 d089983f3e90fbd2c6cba13401889797da2a6a35af081068cf075ee3c359fd30,
EV, and BR to the pre-fusion worker. Run:

```powershell
cargo test --manifest-path src/cpu/Cargo.toml --features compact-cpu --lib --offline --locked three_action_reach_normalization_preserves_exact_bits
python -B -m unittest study.test_native_cadence -v
```

Set COMPACT_STUDY_EXE to the newly compiled native binary for the latter.
