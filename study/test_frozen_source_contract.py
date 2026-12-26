"""Shared envelope and actual geometry identity tests. No solve or CFR."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .frozen_source import (make_frozen_receipt, validate_frozen_receipt,
                            receipt_sha256, bind_consumed_policy, topology_sha256)
from .storage_target import (FULL, STANDARD, COMPACT, POLICY, RLP, target_expectation,
                             target_intent, verify_target_facets)


def pin(c):
    return c * 64


def raw(**overrides):
    args = dict(backend="cpu", encoding="physical-average/2", input_sha256=pin("1"),
                topology_sha256=pin("2"), game_id=pin("3"), source_commit="a"*40,
                build_sha256=pin("4"), algorithm="compact-dcfr/2", rounds=100,
                public_nodes=600, scope="complete-tree", quality_basis="training-source",
                source_quality={"halfCbb": 0.5, "targetMet": False},
                artifact_sha256=pin("5"), artifact_bytes=400, logical_policy_bytes=400,
                policy_sha256=pin("5"), precision={"bits": 16})
    args.update(overrides)
    return make_frozen_receipt(**args)


def gpu(**overrides):
    args = dict(backend="gpu", encoding="research-gpu-packed-native/1", algorithm="alternating-dcfr/1",
                quality_basis="gpu-checkpoint-not-evaluated", artifact_sha256=pin("6"),
                artifact_bytes=150, mapping_sha256=pin("7"), policy_sha256=None)
    args.update(overrides)
    return raw(**args)


class FrozenSourceContract(unittest.TestCase):
    def test_canonical_and_strict_identity(self):
        r = raw()
        self.assertEqual(receipt_sha256(r), receipt_sha256(dict(reversed(list(r.items())))))
        self.assertNotEqual(receipt_sha256(r), receipt_sha256(raw(rounds=101)))
        for bad in (dict(r, path="/not/authority"), dict(r, rounds=True),
                    dict(r, sourceCommit="abc"), dict(r, gameId="wrong"),
                    dict(r, artifactBytes=399), dict(r, qualityBasis="gpu-checkpoint-not-evaluated"),
                    dict(r, policySha256=None), dict(r, mappingSha256=pin("8")),
                    dict(r, artifactSha256=pin("9")), dict(r, encoding="unknown")):
            with self.assertRaises(ValueError):
                validate_frozen_receipt(bad)
        with self.assertRaises(ValueError):
            raw(source_quality={"halfCbb": math.nan})

    def test_native_raw_vs_logical_and_target_consumption(self):
        r = raw(encoding="physical-average-native/1", artifact_sha256=pin("8"),
                artifact_bytes=200, mapping_sha256=pin("9"))
        g = gpu()
        self.assertEqual(bind_consumed_policy(r, pin("5"), 400)["physicalPolicySha256"], pin("5"))
        self.assertEqual(bind_consumed_policy(g, pin("5"), 400)["physicalPolicySha256"], pin("5"))
        self.assertIsNone(g["policySha256"])  # frozen descriptor stays immutable
        for source, digest, size in ((r, pin("8"), 400), (g, pin("5"), 396), (g, pin("5"), 400.0)):
            with self.assertRaises(ValueError):
                bind_consumed_policy(source, digest, size)
        with self.assertRaises(ValueError):
            gpu(mapping_sha256=None)

    def test_same_topology_witness_as_actual_cpu_and_rlp_adapter(self):
        from . import compact
        from .policy_archive import _witness_sha
        from .test_compact import FRAME
        from itertools import chain
        _, tree = compact.geometry(FRAME)
        with TemporaryDirectory() as d:
            path = Path(d) / "topology.tsv"
            with path.open("wb") as fp:
                for n in chain(tree.trunk, tree.group):
                    fields = (["d",n.seat,n.amount,*(k for k,_ in n.edges)] if n.kind=="d" else
                              ["f",n.seat,int(2*n.amount)] if n.kind=="f" else
                              ["c",n.amount] if n.kind=="c" else ["s",int(2*n.amount)])
                    fp.write((" ".join(map(str,fields))+"\n").encode("ascii"))
            self.assertEqual(topology_sha256(tree), compact.witness(tree,path))
            self.assertEqual(topology_sha256(tree), _witness_sha(tree))

    def test_profiles_and_independent_default_vs_release_gate(self):
        for backend, source in (("cpu", raw()), ("gpu", gpu())):
            for profile, layout in ((FULL, "physical"), (STANDARD, "physical-3"), (COMPACT, "physical-2")):
                intent = target_intent(profile)
                e = target_expectation(profile, backend, "flop")
                self.assertEqual(e["layout"], layout)
                b = bind_consumed_policy(source, pin("5"), 400)
                witness = dict(profile=profile, **e, frozenSourceSha256=b["frozenSourceSha256"],
                               physicalPolicySha256=b["physicalPolicySha256"],
                               verification=dict(byteScope="writer-index", numericAudit="not-independent",
                                                 rootReadback=True, indexedOnAccess=True))
                verify_target_facets(intent, witness, source, start_street="flop",
                                     consumed_policy_sha256=pin("5"), consumed_policy_bytes=400)
                with self.assertRaisesRegex(ValueError, "full readback"):
                    verify_target_facets(intent, witness, source, start_street="flop",
                                         consumed_policy_sha256=pin("5"), consumed_policy_bytes=400, release_gate=True)
                for invalid in (dict(witness, mode="wrong"), dict(witness, frozenSourceSha256=pin("9")),
                                dict(witness, physicalPolicySha256=pin("0")),
                                dict(witness, verification=dict(witness["verification"], rootReadback=False)),
                                dict(witness, verification=dict(witness["verification"], indexedOnAccess=False))):
                    with self.assertRaises(ValueError):
                        verify_target_facets(intent, invalid, source, start_street="flop",
                                             consumed_policy_sha256=pin("5"), consumed_policy_bytes=400)
                witness["verification"]["byteScope"] = "full-readback"
                with self.assertRaisesRegex(ValueError, "unexpected full readback"):
                    verify_target_facets(intent, witness, source, start_street="flop",
                                         consumed_policy_sha256=pin("5"), consumed_policy_bytes=400)
                verify_target_facets(intent, witness, source, start_street="flop",
                                     consumed_policy_sha256=pin("5"), consumed_policy_bytes=400, trust_boundary="uncertain-recovery")
                verify_target_facets(intent, witness, source, start_street="flop",
                                     consumed_policy_sha256=pin("5"), consumed_policy_bytes=400, release_gate=True)
                witness["verification"]["numericAudit"] = "independent-physical-fp64"
                with self.assertRaisesRegex(ValueError, "numeric audit"):
                    verify_target_facets(intent, witness, source, start_street="flop",
                                         consumed_policy_sha256=pin("5"), consumed_policy_bytes=400, release_gate=True)
        self.assertEqual(target_expectation(COMPACT, "cpu", "turn")["layout"], "current-1")
        self.assertEqual(target_expectation(POLICY, "gpu", "flop")["layout"], POLICY)
        self.assertEqual(target_expectation(POLICY,"cpu","turn")["layout"],POLICY)
        self.assertEqual(target_expectation(POLICY,"cpu","river")["layout"],POLICY)
        with self.assertRaises(ValueError):
            target_expectation(POLICY,"gpu","turn")
        with self.assertRaises(ValueError):
            target_expectation(RLP, "cpu", "flop")
        with self.assertRaises(ValueError):
            target_intent(POLICY, quality_audit=True)


if __name__ == "__main__":
    unittest.main()
