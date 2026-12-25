"""Small shared identity envelope for immutable solver average-policy sources.

A receipt binds provenance, not authorization: backend adapters must authenticate
the actual files, descriptor, map, legal geometry and policy bytes. It is never a
training checkpoint or a proof of an independent EV/BR audit.
"""
from hashlib import sha256
from itertools import chain
import json
import re

FORMAT = "asksolver-frozen-policy-source/1"
_BACKENDS = {
    "cpu": {"physical-average/2", "physical-average-native/1"},
    "gpu": {"resident-policy/1", "research-gpu-packed-native/1"},
}
_QUALITY = {"training-source", "physical-source", "gpu-checkpoint-not-evaluated", "not-evaluated"}
_FIELDS = {
    "format", "backend", "encoding", "inputSha256", "topologySha256", "gameId",
    "sourceCommit", "buildSha256", "algorithm", "rounds", "publicNodes", "scope",
    "qualityBasis", "sourceQualitySha256", "artifactSha256", "artifactBytes",
    "logicalPolicyBytes", "policySha256", "mappingSha256", "trainingLayoutSha256",
    "precisionSha256",
}
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_ALGORITHM = re.compile(r"[a-zA-Z0-9./_-]{1,128}\Z")
# JSON integers are also consumed by the TypeScript Product.
_SAFE_INT = (1 << 53) - 1
_MAX_RECORD = 1 << 16


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def canonical_sha(value):
    """Hash an exact bounded JSON record. NaN/inf are not evidence."""
    try:
        raw = json.dumps(value, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("invalid frozen source JSON record") from exc
    _check(len(raw) <= _MAX_RECORD, "frozen source record too large")
    return sha256(raw).hexdigest()


def _digest(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _positive(value):
    return type(value) is int and 0 < value <= _SAFE_INT


def validate_frozen_receipt(receipt):
    """Strict version/field/encoding validation; never authenticates source bytes."""
    _check(type(receipt) is dict and set(receipt) == _FIELDS and receipt["format"] == FORMAT,
           "invalid frozen source receipt")
    v = dict(receipt)
    _check(isinstance(v["backend"], str) and isinstance(v["encoding"], str) and
           v["encoding"] in _BACKENDS.get(v["backend"], ()), "unknown frozen source encoding")
    for field in ("inputSha256", "topologySha256", "gameId", "buildSha256",
                  "sourceQualitySha256", "artifactSha256", "trainingLayoutSha256", "precisionSha256"):
        _check(_digest(v[field]), "invalid frozen source digest: " + field)
    _check(isinstance(v["sourceCommit"], str) and _COMMIT.fullmatch(v["sourceCommit"]) is not None,
           "invalid frozen source commit")
    _check(isinstance(v["algorithm"], str) and _ALGORITHM.fullmatch(v["algorithm"]) is not None,
           "invalid frozen source algorithm")
    for field in ("rounds", "publicNodes", "artifactBytes", "logicalPolicyBytes"):
        _check(_positive(v[field]), "invalid frozen source extent: " + field)
    _check(v["logicalPolicyBytes"] % 4 == 0, "physical average must contain FP32 words")
    _check(isinstance(v["scope"], str) and v["scope"] in ("complete-tree", "complete-subtree"),
           "invalid frozen source scope")
    _check(isinstance(v["qualityBasis"], str) and v["qualityBasis"] in _QUALITY,
           "invalid frozen source quality basis")
    _check(not (v["backend"] == "cpu" and v["qualityBasis"] == "gpu-checkpoint-not-evaluated"),
           "CPU source cannot claim GPU checkpoint")
    _check(v["policySha256"] is None or _digest(v["policySha256"]), "invalid logical policy hash")
    _check(v["mappingSha256"] is None or _digest(v["mappingSha256"]), "invalid native mapping hash")
    encoding = v["encoding"]
    if encoding == "physical-average/2":
        _check(v["artifactSha256"] == v["policySha256"] and
               v["artifactBytes"] == v["logicalPolicyBytes"] and v["mappingSha256"] is None,
               "physical CPU source must bind exact logical bytes")
    elif encoding == "physical-average-native/1":
        _check(v["policySha256"] is not None and v["mappingSha256"] is not None and
               v["artifactBytes"] <= v["logicalPolicyBytes"], "CPU packed source missing raw/logical descriptor binding")
    elif encoding == "research-gpu-packed-native/1":
        _check(v["mappingSha256"] is not None, "GPU packed source missing mapping binding")
    else:  # authenticated RLP manifest pins source bank hashes; logical SHA can be established on consumption
        _check(v["mappingSha256"] is None and v["artifactBytes"] >= v["logicalPolicyBytes"],
               "RLP source extent or mapping inconsistent")
    return v


def make_frozen_receipt(*, backend, encoding, input_sha256, topology_sha256,
                        game_id, source_commit, build_sha256, algorithm, rounds,
                        public_nodes, scope, quality_basis, source_quality,
                        artifact_sha256, artifact_bytes, logical_policy_bytes,
                        policy_sha256=None, mapping_sha256=None,
                        training_layout=None, precision=None):
    """Construct a receipt from a trusted producer's existing source evidence.

    CPU artifactSha256 binds actual raw spool bytes (packed or FP32). GPU
    artifactSha256 binds the authenticated native or RLP manifest. A GPU
    logical-policy digest can remain absent until an exact physical consumer
    streams every bank. It is not an output digest for a lossy stored codec.
    """
    _check(type(source_quality) is dict, "source quality record required")
    _check(training_layout is None or type(training_layout) is dict, "invalid training layout record")
    _check(precision is None or type(precision) is dict, "invalid precision record")
    return validate_frozen_receipt(dict(
        format=FORMAT, backend=backend, encoding=encoding,
        inputSha256=input_sha256, topologySha256=topology_sha256, gameId=game_id,
        sourceCommit=source_commit, buildSha256=build_sha256, algorithm=algorithm,
        rounds=rounds, publicNodes=public_nodes, scope=scope, qualityBasis=quality_basis,
        sourceQualitySha256=canonical_sha(source_quality), artifactSha256=artifact_sha256,
        artifactBytes=artifact_bytes, logicalPolicyBytes=logical_policy_bytes,
        policySha256=policy_sha256, mappingSha256=mapping_sha256,
        trainingLayoutSha256=canonical_sha(training_layout), precisionSha256=canonical_sha(precision)))


def receipt_sha256(receipt):
    return canonical_sha(validate_frozen_receipt(receipt))


def topology_sha256(tree):
    """Same ASCII template witness as compact.witness and policy_archive._witness_sha."""
    h = sha256()
    for n in chain(tree.trunk, tree.group):
        if n.kind == "d":
            fields = ["d", n.seat, n.amount, *(k for k, _ in n.edges)]
        elif n.kind == "f":
            fields = ["f", n.seat, int(2*n.amount)]
        elif n.kind == "c":
            fields = ["c", n.amount]
        else:
            fields = ["s", int(2*n.amount)]
        h.update((" ".join(map(str, fields)) + "\n").encode("ascii"))
    return h.hexdigest()


def bind_consumed_policy(receipt, consumed_sha256, consumed_bytes):
    """Bind the raw physical input traversed by a target encoder.

    Adapters obtain this digest from the *actual authenticated* traversal,
    not from decoded Standard/Compact output and not from caller labels.
    """
    source = validate_frozen_receipt(receipt)
    _check(_digest(consumed_sha256) and type(consumed_bytes) is int and consumed_bytes == source["logicalPolicyBytes"],
           "incomplete logical policy consumption")
    _check(source["policySha256"] in (None, consumed_sha256), "logical source policy changed")
    return dict(frozenSource=source, frozenSourceSha256=receipt_sha256(source),
                physicalPolicySha256=consumed_sha256)
