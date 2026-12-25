"""Exact native-width input into policy-only storage, no physical FP32 spool or replay."""
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from . import compact, frozen_policy
from .frozen_source import make_frozen_receipt, receipt_sha256
from .policy_archive import open_policy, save_policy
from .test_compact import FRAME


class NativePolicyArchive(unittest.TestCase):
    def test_packed_source_single_consumption_and_lossless_reopen(self):
        game, tree = compact.geometry(FRAME)
        slots = tree.turn_cells + tree.river_cells
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            packed, physical = root/"packed", root/"physical"
            packed.mkdir()
            physical.mkdir()
            witness = packed/"topology.tsv"
            with witness.open("wb") as fp:
                for n in chain(tree.trunk, tree.group):
                    fields = (["d", n.seat, n.amount, *(k for k, _ in n.edges)] if n.kind == "d" else
                              ["f", n.seat, int(2*n.amount)] if n.kind == "f" else
                              ["c", n.amount] if n.kind == "c" else ["s", int(2*n.amount)])
                    fp.write((" ".join(map(str, fields))+"\n").encode("ascii"))
            (physical/"topology.tsv").write_bytes(witness.read_bytes())
            topology = compact.witness(tree, witness)
            # Public deterministic raw fixture, not a solved or trained strategy.
            values = np.random.default_rng(734).integers(0, 19, slots, dtype=np.uint16).astype("<u2")
            (packed/frozen_policy.DATA).write_bytes(values.tobytes())
            (packed/frozen_policy.DESCRIPTOR).write_bytes(json.dumps(dict(
                format=frozen_policy.FORMAT, dtype="u16le", bits=16, slots=slots,
                bytes=2*slots, order="physical-average/2", forcedCode=1,
                normalization="positive-sum-uniform-zero/1"), sort_keys=True,
                separators=(",", ":")).encode())
            (physical/"policy.f32").write_bytes(values.astype("<f4").tobytes())
            with frozen_policy.PackedPhysicalPolicy(packed, slots, 16) as reader:
                pins = reader.capture()
            provenance = dict(sourceCommit="a"*40, candidateSha256="b"*64,
                              evCbb=[0.,0.], brCbb=[1.,1.], trainingEvCbb=[0.,0.],
                              trainingBrCbb=[1.,1.], halfCbb=1., rounds=100, stop="rounds",
                              targetCbb=0., targetMet=False, solverTargetMet=False,
                              auditRequested=False, scoreSource="training", bits=16,
                              policySourceEncoding=frozen_policy.FORMAT, **pins)
            input_sha=sha256(FRAME).hexdigest()
            quality={k:provenance[k] for k in ("evCbb","brCbb","trainingEvCbb","trainingBrCbb","halfCbb","rounds",
                                                "stop","targetCbb","targetMet","solverTargetMet","auditRequested","scoreSource")}
            meta=compact.metadata(game,tree,dict(provenance,inputSha256=input_sha,topologySha256=topology))
            sealed=make_frozen_receipt(backend="cpu",encoding=frozen_policy.FORMAT,input_sha256=input_sha,
                topology_sha256=topology,game_id=meta["gameId"],source_commit=provenance["sourceCommit"],
                build_sha256=provenance["candidateSha256"],algorithm="compact-dcfr/2",rounds=100,
                public_nodes=tree.nodes,scope="complete-tree",quality_basis="training-source",
                source_quality=quality,artifact_sha256=pins["nativePolicySha256"],artifact_bytes=2*slots,
                logical_policy_bytes=4*slots,policy_sha256=pins["policySha256"],
                mapping_sha256=pins["nativePolicyDescriptorSha256"],precision={"bits":16})
            with mock.patch("study.replay.Replay.run", side_effect=AssertionError("unexpected value replay")), \
                 mock.patch("study.stream_eval._library", side_effect=AssertionError("unexpected evaluator")), \
                 mock.patch.object(frozen_policy.PackedPhysicalPolicy,"capture",side_effect=AssertionError("duplicate capture")):
                r=save_policy(FRAME,packed,root/"packed.rls",provenance,frozen_source=sealed)
                r2=save_policy(FRAME,physical,root/"physical.rls",dict(scoreSource="training",rounds=100))
                self.assertEqual(r["provenance"]["frozenSourceSha256"],receipt_sha256(sealed))
                self.assertEqual(r["provenance"]["physicalPolicySha256"],pins["policySha256"])
                self.assertEqual(r["nativeFreezeRead"]["readPackedBytes"],2*slots)
                self.assertEqual(r["nativeFreezeRead"]["captureSeconds"],0.)
                self.assertFalse((packed/"policy.f32").exists())
                with open_policy(root/"packed.rls",r["manifestSha256"]) as a, open_policy(root/"physical.rls",r2["manifestSha256"]) as b:
                    self.assertTrue(a.verify())
                    self.assertEqual(a.policy_summary([]),b.policy_summary([]))
                    for path in ([],[0,0,"2c",0,0,"3c"]):
                        summary=a.policy_summary(path)
                        self.assertEqual(summary,b.policy_summary(path))
                        self.assertEqual(summary["ev"],[None,None])
                        for seat in (0,1):
                            self.assertEqual(a.policy_page(path,seat),b.policy_page(path,seat))
                with self.assertRaisesRegex(ValueError,"requires trusted"):
                    save_policy(FRAME,packed,root/"no-receipt.rls",provenance)
                with self.assertRaisesRegex(ValueError,"quality mismatch"):
                    save_policy(FRAME,packed,root/"wrong-quality.rls",dict(provenance,halfCbb=2),frozen_source=sealed)
                rejected=root/"readback-rejected.rls"
                def reject_before_publish(candidate,digest):
                    self.assertFalse(rejected.exists())
                    with open_policy(candidate,digest) as db:
                        self.assertEqual(db.policy_summary([])["ev"],[None,None])
                    raise ValueError("independent readback rejected")
                with self.assertRaisesRegex(ValueError,"independent readback rejected"):
                    save_policy(FRAME,packed,rejected,provenance,frozen_source=sealed,validate=reject_before_publish)
                self.assertFalse(rejected.exists())
                raw=bytearray((packed/frozen_policy.DATA).read_bytes());raw[0]^=1
                (packed/frozen_policy.DATA).write_bytes(raw)
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    save_policy(FRAME,packed,root/"corrupt.rls",provenance,frozen_source=sealed)
                self.assertFalse((root/"corrupt.rls").exists())


if __name__ == "__main__":
    unittest.main()
