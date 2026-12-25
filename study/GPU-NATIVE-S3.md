# GPU staged native frozen source to valued S3 (P0 candidate)

An additive route to the existing Full (physical), Standard (physical-3), or Compact (physical-2) codec. No strategy-only/lazy-value substitute and no precision downgrade. Existing direct-full and explicit RLP remain unchanged. Actual CUDA and Product joint acceptance are still required.

## Entry points and evidence
- worker.py storage-capabilities --source-commit SHA40 : cold host-only compatibility probe, no CUDA initialization. Returns native build/evaluator identities, worker/study module digests and all three profile contracts. Package manifest independently pins actual source commit.
- worker.py plan|preflight INPUT --dcfr --auto-layout-v2 --direct-study MODE
- worker.py solve INPUT OUTPUT.rls --dcfr --auto-layout-v2 --direct-study MODE --source-commit SHA40 [--study-limit-mib N] [--audit] [--study-verify-quality]. MODE=full|standard|compact.
- worker.py resume-study LEASE OUTPUT.rls --lease-sha256 SHA --storage MODE [--study-limit-mib N] [--cancel FILE] [--timeout N]. No solver or GPU initialization; exact lease target, receipt, manifest, input/build/map/layout/rounds/source quality and source commit are bound; authenticates the whole retained native source before encoding. Corrupt source rejects, no silent retrain.

Freeze one E6M9 representative average at a time plus FP32 flop through existing packed-native writer, then free solver/driver/monitor. Private staged native is not a registered Study or silent reader default. No RLP lock reference. Context-verified teardown seals an immutable writer-index lease; resume requires lease hash. Success atomically promotes valued S3 and retires source/lease, with cleanup failures reported. Failed/cancelled encode retains complete context-bound freeze pending recovery, archiveByteVerified=false when not fully consumed. Incomplete freeze cannot be used. Successful resume leaves source retirement to Product after registration.

NativePhysicalSource verifies chunks and mapping, calls existing C++ decoder on one representative and one physical group at a time, binds physical bank hashes and logical input traversal. E6M9 is decoded exactly to original worker exposed raw FP32 averages. No whole-tree physical spool or RLP intermediate.
- Full uses shared value-only group encoder and root replay, no default independent BR. Explicit quality audit uses physical BR.
- Standard/Compact use existing raw source evaluation, quantized decoded replay, residual corrections and root check. These are required stored values, not optional audit.
- Default output writer/index and independent sampled cold root/turn/river readback; lazy block access authenticates hashes. No claim of independent whole-archive bytes or semantics. Explicit --audit scans bytes once; --study-verify-quality evaluates actual decoded-policy EV/BR.
- Frozen source receipt distinct from target witness. Checkpoint quality is not stored-policy quality; no fake targetMet or BR. Host and stage disk admission fails closed; one serial encoder, bounded representative and physical buffers.

## Measured host-only differential (no CUDA)
Exact de712efa training geometry, existing test_packed_native.Pulls RNG 1225, 137,849 physical nodes, hands 3/4. One host sample per configuration, GPU pull callbacks copy fixture bytes, not measured hardware D2H. Same raw logical FP32 policy SHA 179cc3020bc774fe5eb48327a956114b8aa7f0af13870a9090b83bd40d8913d4, 1,434,780 bytes. Old direct Full actually ran physical encoder and independent BR; archive compression level differs.

| Path | Host time s | Archive bytes | Stage bytes | Modeled native pull bytes |
|---|---:|---:|---:|---:|
| legacy direct Full (BR) | 0.547 | 952,859 | 0 | 390,200 |
| native freeze only | 0.00760 | — | 397,204 | 390,200 |
| staged Full value-only (after freeze) | 0.536 | 942,363 | above | 0 additional |
| staged Standard | 1.106 | 859,416 | above | 0 additional |
| staged Compact | 1.096 | 576,906 | above | 0 additional |

Native file bytes ~27.7% of logical physical bytes in this suit-sharing fixture, not universal. Each staged path read 390,200 native payload bytes. Broad non-symmetric boards may require more reps and repeated disk reads if physical order revisits them; memory remains bounded. Real GPU timings/VRAM/residency/stage costs unmeasured. Keep legacy direct Full as optimized alternative; staged Full benefit is separable recovery, not demonstrated hardware acceleration.

Differential tests: actual host C++ + independent old physical scatter RLP test oracle (no training), shared and unshared suit cases, all 2,402 block SHA values match corresponding existing S3 codec, cold root/turn/river metrics exact. Explicit test-only full byte scan. Wrong source, host budget, cancellation and corrupt last chunk reject. Actual worker command lifecycle with explicitly fake CUDA owner, real native/S3 writers: all modes after solver/device/monitor close; cancel before/after freeze, wrong target/lease digest, corrupted retained source and explicit recovery no retrain/pull; success cleanup and capability probe. Do not conflate with real CUDA acceptance.

Dependencies: shared frozen-source and target intent/witness A commits 1798c836 and 878df8fa onward; C shared Full value-only ABI 663a7b7716f3941f526481219a0c0e2aa26201a7. GPU patch owns worker and GPU-specific files only. Product stage must carry matching source modules and evaluator, use capability probe and actual package Core SHA. Real release acceptance still requires paired CPU/GPU saves, byte/semantic archive evidence and user-facing reopen.
