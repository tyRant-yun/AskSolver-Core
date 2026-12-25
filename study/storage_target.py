"""Cross-backend storage intent and verification semantics, independent of encoder choices."""
from .frozen_source import bind_consumed_policy, validate_frozen_receipt

FULL = "s3-valued-full/1"
STANDARD = "s3-valued-standard/1"
COMPACT = "s3-valued-compact/1"
POLICY = "policy-lossless-1"
RLP = "resident-policy/1"
PROFILES = (FULL, STANDARD, COMPACT, POLICY, RLP)
BYTE_SCOPES = ("writer-index", "full-readback")
NUMERIC_AUDITS = ("not-independent", "independent-physical-fp64")
DISPLAY_EV_TOLERANCE_BB = 0.01
DISPLAY_PROBABILITY_TOLERANCE = 0.001  # 0.1 percentage point, probability fraction


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def target_expectation(profile, backend, start_street):
    """Exact current-profile semantics, not a claim that a producer is deployed."""
    _check(profile in PROFILES and backend in ("cpu", "gpu"), "unknown storage profile")
    _check(start_street in ("flop", "turn", "river"), "unknown start street")
    _check(backend != "gpu" or start_street == "flop", "GPU starts on flop")
    if profile == POLICY:
        _check(start_street == "flop", "policy-lossless-1 supports flop-start only")
        return dict(mode="compact", layout=POLICY, strategyEncoding="raw-average-fp32",
                    valueCoverage="strategy-reach-only/fixed-policy-lazy")
    if profile == RLP:
        _check(backend == "gpu", "RLP is an explicit GPU strategy export")
        return dict(mode="rlp", layout=RLP, strategyEncoding="raw-average-fp32",
                    valueCoverage="strategy-reach-only/explicit-fixed-policy")
    mode = {FULL: "full", STANDARD: "standard", COMPACT: "compact"}[profile]
    # Existing CPU turn/river S3 modes share current-1 lossless representation.
    if start_street != "flop":
        return dict(mode=mode, layout="current-1", strategyEncoding="raw-average-fp32",
                    valueCoverage="precomputed-current/lossless-river-replay")
    if profile == FULL:
        return dict(mode=mode, layout="physical", strategyEncoding="raw-average-fp32",
                    valueCoverage="precomputed-front/lossless-river-replay")
    return dict(mode=mode, layout="physical-3" if profile == STANDARD else "physical-2",
                strategyEncoding="river-positive-simplex/1" if profile == STANDARD else "river-positive-simplex/2",
                valueCoverage="precomputed-front/residual-river-replay")


def target_intent(profile, *, byte_audit=False, quality_audit=False):
    _check(profile in PROFILES and type(byte_audit) is bool and type(quality_audit) is bool,
           "invalid storage target intent")
    _check(not (profile in (POLICY, RLP) and quality_audit),
           "strategy-only profile does not materialize whole-tree quality during save")
    return dict(profile=profile, audit="independent-full" if byte_audit else "writer-and-index",
                qualityAudit=quality_audit)


def verify_target_facets(intent, actual, source, *, start_street, consumed_policy_sha256,
                         consumed_policy_bytes, release_gate=False, trust_boundary="fresh"):
    """Check a target witness, not a substitute for actual encoder/readback tests.

    Fresh operation can claim writer-index + root readback, never full-byte scan
    or independent BR without corresponding actual evidence. Release gate is
    deliberately stronger: independent full byte readback is required for CI.
    """
    _check(type(intent) is dict and set(intent) == {"profile", "audit", "qualityAudit"},
           "invalid storage target intent")
    expected = target_intent(intent["profile"], byte_audit=intent["audit"] == "independent-full",
                             quality_audit=intent["qualityAudit"])
    _check(expected == intent, "invalid storage target intent")
    frozen = validate_frozen_receipt(source)
    binding = bind_consumed_policy(frozen, consumed_policy_sha256, consumed_policy_bytes)
    e = target_expectation(intent["profile"], frozen["backend"], start_street)
    keys = {"profile", "mode", "layout", "strategyEncoding", "valueCoverage",
            "frozenSourceSha256", "physicalPolicySha256", "verification"}
    _check(type(actual) is dict and set(actual) == keys, "invalid target witness")
    _check(actual["profile"] == intent["profile"] and all(actual[k] == v for k, v in e.items()),
           "target profile semantics changed")
    _check(actual["frozenSourceSha256"] == binding["frozenSourceSha256"] and
           actual["physicalPolicySha256"] == binding["physicalPolicySha256"],
           "target source mismatch")
    v = actual["verification"]
    _check(type(v) is dict and set(v) == {"byteScope", "numericAudit", "rootReadback", "indexedOnAccess"},
           "invalid target verification")
    _check(v["byteScope"] in BYTE_SCOPES and v["numericAudit"] in NUMERIC_AUDITS and
           v["rootReadback"] is True and v["indexedOnAccess"] is True,
           "missing source/target readback evidence")
    _check(trust_boundary in ("fresh", "import", "uncertain-recovery"), "invalid verification boundary")
    if release_gate or intent["audit"] == "independent-full" or trust_boundary != "fresh":
        _check(v["byteScope"] == "full-readback", "independent full readback required")
    else:
        _check(v["byteScope"] == "writer-index", "unexpected full readback on fresh default")
    _check((v["numericAudit"] == "independent-physical-fp64") == intent["qualityAudit"],
           "numeric audit differs from explicit intent")
    return dict(actual)
