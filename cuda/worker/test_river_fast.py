"""Unraked G6, fused propagation, river sharing and physical RLP export."""
from contextlib import closing
from itertools import combinations
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import audit
from game import DECK, Game, HERE, Tree
import resident_layout as layout
from test_resident_layout import fixture


class FastTests(unittest.TestCase):
    def test_river_maps(self):
        game = Game(fixture())
        physical = Tree(game)
        old = layout.prepare(game, Tree(game), True, True, g6=True, fused=True)
        t = layout.prepare(game, physical, True, True, g6=True, fused=True, river_iso=True)
        self.assertLess(t.state, old.state)
        self.assertEqual(len(t.rivers), 23)
        self.assertEqual(layout.description(physical, t, True, True)["riverGroups"], 1429)
        for k, (skip, gpu) in t.rivers.items():
            for s, (device, lookup, sync, offsets) in enumerate(gpu):
                width = game.widths[s]
                self.assertTrue(all(sync[x] == x for x in sync))
                self.assertTrue(all(x+len(sync) <= t.infos[k][0] for x in offsets))
                for i, code in enumerate(lookup):
                    self.assertNotIn(code >> 16, skip)
                    src = (1+(code >> 16))*width + (code & 65535)
                    self.assertEqual(t.infos[k][3][s][width+i], device[src])
                    if i//width in skip:
                        self.assertEqual(device[width+i], 65535)
        with self.assertRaises(ValueError):
            layout.prepare(game, Tree(game), True, True, g6=True, river_iso=True)

    def test_private_orbits_and_writer_uniqueness(self):
        for board in (["2s", "7s", "Jh"], ["2s", "7s", "Js"]):
            spec = fixture()
            spec["board"] = board
            if len(set(c[1] for c in board)) == 1:
                spec["ranges"][0]["AhKh"] = .6
                spec["ranges"][1]["AhQh"] = .7
            g = Game(spec)
            t = layout.prepare(g, Tree(g), True, True, True, True, True, True, True)
            old = layout.prepare(g, Tree(g), True, True, True, True, True, True)
            self.assertLess(t.state, old.state)
            self.assertLess(t.reach_words, old.reach_words)
            for k, (skip, gpu) in t.rivers.items():
                for s, width in enumerate(g.widths):
                    writer = t.writers[k, s]
                    device, lookup, _, _ = gpu[s]
                    for i in range(48):
                        start = (i+1)*width
                        ids = [x for x in writer[start:start+width] if x != 65535]
                        self.assertEqual(ids, list(range(len(ids))))
                        for h in range(width):
                            code = lookup[i*width+h]
                            target = (1+(code >> 16))*width + (code & 65535)
                            self.assertEqual(t.infos[k][3][s][start+h], writer[target])
                            if i not in skip:
                                self.assertEqual(device[start+h], writer[target])
        with self.assertRaises(ValueError):
            layout.prepare(g, Tree(g), True, True, g6=True, fused=True, hand_iso=True)

    @unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires CUDA")
    def test_unraked_showdown(self):
        import numpy as np
        from driver import Driver, F, Q, U
        from river_fast import _tables

        spec = fixture()
        rng = np.random.default_rng(812)
        hands = ["".join(p) for p in combinations([c for c in DECK if c not in spec["board"]], 2)]
        spec["ranges"] = [{str(k): 1. for k in rng.choice(hands, n, replace=False)} for n in (799, 800)]
        g = Game(spec)
        ranks = audit.Ranks(g)
        with closing(Driver()) as d:
            mod = d.module(HERE/"kernels/g6.ptx")
            for s in (0, 1):
                a, b = g.masks[s], g.masks[1-s]
                h, v = len(a), len(b)
                packed = [d.upload(U, np.frombuffer(x, "<u4")) for x in _tables(a, b, ranks.lookup[s])]
                compatible = (np.array(a)[:, None] & np.array(b)) == 0
                rows = [0, 13, 100, 459, 1175]
                reach = rng.random((len(rows), v), dtype=np.float32)
                reach[0] = 0
                reach[1, 1:] = 2**-60
                reach[2, 3:] = 0
                reach[3] *= 2**-105
                desc = b"".join(struct.pack("<IIf", i, i | i << 11, 0.25) for i in range(len(rows)))
                args = [d.alloc(4*len(rows)*h), d.upload(F, reach.ravel()), *packed, U(h), U(v),
                        d.upload(U, np.frombuffer(desc, "<u4")), d.upload(Q, b), d.upload(U, rows)]
                expected, scale = [], []
                for i, board in enumerate(rows):
                    x = np.array(ranks.ranks[s][board*h:(board+1)*h], dtype=np.int64)[:, None]
                    y = np.array(ranks.ranks[1-s][board*v:(board+1)*v], dtype=np.int64)
                    mass = np.where(compatible & (x != 0) & (y != 0), reach[i].astype(float)*.25, 0.)
                    expected.extend(np.sum(np.sign(x-y)*mass, axis=1))
                    scale.extend(mass.sum(axis=1))
                for name, tol in (("showdown", 2e-7), ("showdown_train", 4e-6)):
                    d.write(F, args[0], [float("nan")] * (len(rows)*h))
                    d.launch(d.invocation(d.function(mod, name), 64, len(rows), *args))
                    error = abs(np.array(d.read(args[0], h*len(rows))) - expected)
                    self.assertTrue(np.all(error <= tol*np.array(scale) + 1e-44), (name, error.max()))

    @unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires CUDA and Study")
    def test_export_and_replay(self):
        from study import stream, store

        with TemporaryDirectory() as folder:
            p = Path(folder)
            spec = fixture()
            for seat in spec["streetMenus"]["river"]:
                seat["bet"] = "33%,50%,75%,100%,jam"
            (p/"game.json").write_text(json.dumps(spec))
            flags = ["--dcfr", "--turn-iso", "--e6m9", "--g6"]
            for i, extra in enumerate(([], ["--fused-reach"], ["--fast-export"],
                                       ["--river-iso"], ["--frontier-batches"], ["--hand-iso"])):
                flags += extra
                out = p/f"{i}.rlp"
                r = subprocess.run([sys.executable, "-B", HERE/"worker.py", "solve",
                                    p/"game.json", out, "--rounds", "8", *flags], capture_output=True)
                self.assertEqual(r.returncode, 0, (r.stdout, r.stderr))
                row = json.loads(r.stdout)
                self.assertFalse(row["archiveVerified"])
                data = out.read_bytes()[:row["trainingLayout"]["physicalPolicyBytes"]]
                if i in (1, 2, 4):
                    self.assertEqual(data, prev)
                prev = data
                if i in (2, 4, 5):
                    dst = out.with_suffix(".rls")
                    study = stream.produce(out, row["manifestSha256"], dst, mode="full", verify_quality=True)
                    self.assertTrue(study["quality"])
                    ev = study["quality"]["evBb"] + study["quality"]["brBb"]
                    for key, x in zip(("bb_ev", "sb_ev", "bb_br", "sb_br"), ev, strict=True):
                        self.assertAlmostEqual(row["gpu"][key], x, delta=.0002)
                    with store.open_study(dst, study["manifestSha256"]) as db:
                        self.assertTrue(db.verify())

    @unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires CUDA and Study")
    def test_direct_full(self):
        from study import codec, gpu_bridge, parallel_full, store

        with TemporaryDirectory() as folder:
            p = Path(folder)
            src = p/"game.json"
            src.write_text(json.dumps(fixture()))

            def solve(path, *flags, ok=True):
                result = subprocess.run([sys.executable, "-B", HERE/"worker.py", "solve",
                                         src, path, "--rounds", "8", "--dcfr", *flags],
                                        capture_output=True)
                self.assertEqual(result.returncode, 0 if ok else 1, (result.stdout, result.stderr))
                row = json.loads(result.stdout)
                self.assertEqual(row["ok"], ok)
                self.assertFalse(list(p.glob("*.partial")))
                self.assertFalse((p/".study-save.lock").exists())
                return row

            direct = p/"direct.rls"
            flags = ["--e6m9", "--fast-export"]
            for extra in (["--full-workers", "0"], ["--full-limit-mib", "0"],
                          ["--target-half-pct", "0.000001"]):
                solve(direct, *flags, "--direct-full", *extra, ok=False)
                self.assertFalse(direct.exists())

            # The lease appears only once publication starts. A bad trace
            # directory fails later, after verification and CUDA shutdown.
            cancelled = solve(direct, *flags, "--direct-full", "--cancel", p/".study-save.lock", ok=False)
            self.assertEqual(cancelled["code"], "cancelled")
            self.assertFalse(direct.exists())
            solve(direct, *flags, "--direct-full", "--trace", p/"absent"/"trace.gz", ok=False)
            self.assertFalse(direct.exists())

            for i, extra in enumerate(([], ["--turn-iso", "--g6", "--fused-reach",
                                             "--frontier-batches", "--river-iso", "--hand-iso"])):
                src_policy, reference = p/f"{i}.rlp", p/f"{i}.rls"
                audit_flag = ["--audit"] if i == 0 else []
                chosen = ["--auto-layout-v2"] if i else flags
                result = solve(direct, *chosen, "--direct-full", "--full-workers", "2", *audit_flag)
                if i:
                    preflight = subprocess.run([sys.executable, "-B", HERE/"worker.py", "preflight", src,
                                                "--dcfr", "--auto-layout-v2", "--direct-full"],
                                               check=True, capture_output=True)
                    admission = json.loads(preflight.stdout)
                    for field in ("encoderSha256", "fullPlan", "trainingLayout", "layoutSelection",
                                  "estimatedGpuBufferBytes", "policyExport"):
                        self.assertEqual(admission[field], result[field])
                self.assertEqual(result["residency"]["training"]["owned"], result["gpu"]["owned"])
                for stage in result["residency"].values():
                    self.assertGreaterEqual(stage["localFloor"], stage["owned"])
                self.assertGreater(result["fullPlan"]["archiveBytes"], 0)
                self.assertEqual(result["archiveVerified"], bool(audit_flag))
                self.assertEqual(result["study"]["archiveVerified"], bool(audit_flag))
                self.assertEqual(result["study"]["verifySeconds"] > 0, bool(audit_flag))
                self.assertEqual(list(p.glob("*.rlp")), [] if not i else [p/"0.rlp"])
                policy = solve(src_policy, *flags, *extra, *audit_flag)
                self.assertEqual(policy["archiveVerified"], bool(audit_flag))
                expected = parallel_full.save(src_policy, policy["manifestSha256"], reference, workers=2)
                self.assertEqual(result["quality"], expected["quality"])
                self.assertEqual(result["study"]["representativeBanks"], 36 if i else 49)
                with store.open_study(direct, result["manifestSha256"]) as a, \
                     store.open_study(reference, expected["manifestSha256"]) as b:
                    self.assertNotIn("manifestSha256", a.meta["provenance"])
                    with self.assertRaisesRegex(ValueError, "RLP manifestSha256"):
                        gpu_bridge._reference(a)
                    self.assertEqual(a.meta["gameId"], b.meta["gameId"])
                    self.assertTrue(a.verify())
                    self.assertEqual(len(a._blocks.index), 2402)
                    for key in b._blocks.index:
                        self.assertEqual(codec.unpack(a._blocks._raw(key), 8 << 20),
                                         codec.unpack(b._blocks._raw(key), 8 << 20), key)
                direct.unlink()


if __name__ == "__main__":
    unittest.main()
