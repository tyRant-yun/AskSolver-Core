"""CI storage gates. Public test vectors only, no trained private strategy."""
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import analysis, reports, storage, store, stream
from .audit_s3 import audit
from .capacity import Budget, LIMITS, MIB, publish, recover
from .test_evaluate import spot
from .test_store import fixture as s1_reports
from .test_stream_eval import fixture


class Study3(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def test_targets_are_advisory_and_enospc_rolls_back(self):
        dest = self.folder / "out"
        with patch("study.capacity.disk_usage") as disk:
            disk.return_value.free = 8 * 1024 * MIB
            for mode, target in LIMITS.items():
                estimate = target + 256 * MIB
                plan = Budget().plan(dest, mode, estimate)
                self.assertTrue(plan["aboveTarget"])
                self.assertFalse(plan["reasons"])
                self.assertGreaterEqual(plan["writableBytes"], estimate)
                self.assertIn("study byte limit", Budget(study_bytes=target).plan(
                    dest, mode, estimate)["reasons"])
                self.assertIn("library byte limit", Budget(library_bytes=target).plan(
                    dest, mode, estimate)["reasons"])
                with self.assertRaises(OSError):
                    with publish(dest, mode, estimate, Budget()) as sink:
                        sink.write(b"start")
                        with patch.object(sink.fp, "write", side_effect=OSError(28, "disk full")):
                            sink.write(b"end")
                self.assertFalse(list(self.folder.iterdir()))

    def test_projected_parallel_standard_and_compact_are_wire_exact(self):
        from . import archive
        from .replay import Layout, Replay
        import numpy as np
        from threading import Event

        src = self.folder / "projection.rlp"
        spec = spot("jam")
        spec["streetMenus"]["flop"][0]["bet"] = "jam"
        spec["streetMenus"]["turn"][1]["bet"] = "jam"
        spec["ranges"] = [{"AcAd": 1, "QcQd": .3, "AcKh": .01},
                          {"AcAd": 1, "KcKd": .25, "8h8s": 2**-90}]
        pin = fixture(src, spec)
        # Include early all-ins, unused actions and blocker-sensitive tiny reach.
        with archive.source(src, pin) as (g, tree, _, top, banks):
            layout = Layout(tree)
            group, _, policy, _ = next(banks)
            raw, projected, summary = [Replay(g, tree, top) for _ in range(3)]
            va, aa = raw.run(layout, group, policy)
            vb, ab = projected.run(layout, group, policy, projection="rivers")
            summary.run(layout, group, policy, projection="summary")
            for river in range(1, 49):
                np.testing.assert_array_equal(va[layout.rows[river]], vb[layout.rows[river]])
                np.testing.assert_array_equal(aa[layout.slots[river]], ab[layout.slots[river]])
            np.testing.assert_array_equal(raw.sums, projected.sums)
            np.testing.assert_array_equal(raw.sums, summary.sums)
            full_root, _ = raw.run(Layout(tree, trunk=True), 0, top)
            short_root, actions = summary.run(Layout(tree, trunk=True), 0, top, projection="summary")
            np.testing.assert_array_equal(full_root[0, 0], short_root[0, 0])
            np.testing.assert_array_equal(raw.root, summary.root)
            self.assertEqual(actions.size, 0)
            with self.assertRaises(InterruptedError):
                summary.run(layout, group, policy, projection="rivers", cancel=lambda: True)
        from .stream_eval import evaluate
        reader = __import__("study.rlp", fromlist=["_reader"])._reader(None)
        with reader.open_session_archive(src) as fp:
            g, tree, _ = reader.metadata(fp, pin)
            with self.assertRaises(InterruptedError):
                next(evaluate(fp, g, tree, cancel=lambda: True))
        for mode in ("standard", "compact"):
            files = [self.folder / f"{mode}-{n}.rls" for n in (1, 2)]
            for n, path in enumerate(files, 1):
                phases = []
                with archive.source(src, pin) as inputs:
                    receipt = archive.save_banks(path, *inputs, mode=mode, audit=False, workers=n,
                                                 activity=lambda **state: phases.append(state))
                self.assertEqual(phases[0]["phase"], "evaluate-bank")
                self.assertIsNone(phases[0]["estimatedRemainingSeconds"])
                self.assertIn("wait-encode" if n == 2 else "replay-quantized", {p["phase"] for p in phases})
                self.assertTrue(all(p["estimatedRemainingSeconds"] is None for p in phases if p["completedGroups"] < 3))
                with store.open_study(path, receipt["manifestSha256"]) as db:
                    self.assertTrue(db.verify())
                    self.assertTrue(db._blocks.verify_semantic())
                self.assertEqual(receipt["saveTimings"]["bank_groups_completed"], 50)
                self.assertEqual(receipt["saveTimings"]["encoder_workers"], n)
                self.assertLessEqual(receipt["saveTimings"]["maximum_pending_banks"], n)
            self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
        cancel = Event()
        target = self.folder / "cancelled.rls"
        spans = {}
        with archive.source(src, pin) as inputs:
            with self.assertRaises(InterruptedError):
                archive.save_banks(target, *inputs, mode="standard", audit=False,
                                   workers=2, timings=spans, cancel=cancel.is_set,
                                   progress=lambda i, n: cancel.set())
        self.assertFalse(target.exists())
        self.assertEqual(spans["bank_groups_completed"], 1)
        self.assertFalse((self.folder / ".study-save.lock").exists())
        self.assertFalse(list(self.folder.glob("*.partial")))

    def test_private_cpu_spool_hashes_consumed_bytes_and_preserves_old_wire(self):
        from . import archive, candidate, compact
        from .test_compact import FRAME
        from itertools import chain, combinations
        from hashlib import sha256
        import numpy as np
        from cuda.worker.game import DECK

        g, tree = compact.geometry(FRAME)
        tree.layouts(g.masks, g.cards)
        spool = self.folder / "frozen"
        spool.mkdir()
        with (spool / "topology.tsv").open("w", encoding="ascii", newline="\n") as file:
            for n in chain(tree.trunk, tree.group):
                fields = (["d", n.seat, n.amount, *(k for k, _ in n.edges)] if n.kind == "d" else
                          ["f", n.seat, int(2*n.amount)] if n.kind == "f" else
                          ["c", n.amount] if n.kind == "c" else ["s", int(2*n.amount)])
                file.write(" ".join(map(str, fields)) + "\n")
        path = spool / "policy.f32"
        rng = np.random.default_rng(1225)
        with path.open("wb") as file:
            for count in [tree.units[0], *(i[0] for i in tree.infos)]:
                file.write(rng.integers(0, 5, count).astype("<f4").tobytes())
        expected = sha256(path.read_bytes()).hexdigest()
        previous = self.folder / "old.rls"
        output = self.folder / "new.rls"
        with compact.source(FRAME, spool, {}, audit=False) as inputs:
            archive.save_banks(previous, *inputs, mode="standard", audit=False)
        result = compact.save_shared(FRAME, spool, output, {}, mode="standard",
                                     budget=Budget(), audit=False, workers=2)
        self.assertEqual(result["provenance"]["policySha256"], expected)
        self.assertEqual(result["saveTimings"]["owned_policy_banks"], 49)
        self.assertEqual(result["saveTimings"]["policy_copy_bytes"], 0)
        self.assertGreater(result["saveTimings"]["archive_packet_bytes"], 0)
        self.assertGreater(result["saveTimings"]["dense_evaluation_bytes"], 0)
        self.assertEqual(previous.read_bytes(), output.read_bytes())
        bad = self.folder / "wrong.rls"
        with self.assertRaisesRegex(ValueError, "frozen source identity mismatch"):
            compact.save_shared(FRAME, spool, bad, {"policySha256": "0"*64}, mode="standard",
                                budget=Budget(), audit=False, workers=2)
        self.assertFalse(bad.exists())
        self.assertFalse((self.folder / ".study-save.lock").exists())
        # Admission must preserve the viable single-worker path; optional overlap
        # cannot override memory caps or enable itself for tiny banks.
        combos = list(combinations((c for c in DECK if c not in ("Jh", "9d", "2d")), 2))
        lines = FRAME.decode().splitlines()
        lines[5] = ",".join("".join(x)+":1" for x in combos[:64])
        lines[6] = ",".join("".join(x)+":1" for x in combos[48:144])
        _, medium = compact.geometry(("\n".join(lines)+"\n").encode())
        native = dict(banks=1, workspace=100, replay=100, budget=10**10, bound="ram")
        small = candidate.capacity(tree, native, 10**10, None, "standard", audit=False, threads=28)
        serial = candidate.capacity(medium, native, 10**10, None, "standard", audit=False, threads=1)
        parallel = candidate.capacity(medium, native, 10**10, None, "standard", audit=False, threads=28)
        constrained = candidate.capacity(medium, dict(native, budget=serial["peakBytes"]),
                                         10**10, None, "standard", audit=False, threads=28)
        self.assertEqual(small["encoderWorkers"], 1)
        self.assertEqual(parallel["encoderWorkers"], 2)
        self.assertGreater(parallel["saveBytes"], serial["saveBytes"])
        self.assertEqual(constrained["encoderWorkers"], 1)
        self.assertTrue(constrained["canComplete"])
        fallen = dict(parallel)
        self.assertTrue(candidate.serial_if_headroom_changed(fallen, serial["saveBytes"], "standard", False))
        self.assertEqual(fallen["encoderWorkers"], 1)
        self.assertEqual(fallen["saveBytes"], serial["saveBytes"])
        self.assertFalse(candidate.serial_if_headroom_changed(dict(parallel), serial["saveBytes"]-1, "standard", False))

    def test_parallel_full(self):
        src = self.folder/"x.rlp"
        digest = fixture(src, spot("jam"))
        baseline = self.folder/"scalar.rls"
        original = stream.produce(src, digest, baseline, mode="full", verify_quality=True)
        for workers in (1, 4):
            dst = self.folder/f"p{workers}.rls"
            progress = []
            receipt = stream.produce(src, digest, dst, workers=workers, mode="full",
                                     fast_full=True, progress=progress.append)
            self.assertEqual(progress, list(range(1, 50)) + [0])
            self.assertEqual(original["manifestSha256"], receipt["manifestSha256"])
            self.assertEqual(baseline.read_bytes(), dst.read_bytes())
            for key in ("evBb", "brBb", "halfPct"):
                self.assertEqual(receipt["quality"][key], original["quality"][key])
        progress = []
        job = self.folder/"job.rls"
        storage.save_once(src, digest, job, mode="full", fast_full=True,
                          progress=lambda i, n: progress.append((i, n)))
        self.assertEqual(progress[-1], (2402, 2402))
        self.assertEqual(job.read_bytes(), baseline.read_bytes())
        self.assertTrue(storage.save_once(src, digest, job, mode="full", fast_full=True)["reused"])
        dest = self.folder/"missing.rls"
        with self.assertRaises(ValueError):
            stream.produce(src, digest, dest, fast_full=True)
        with self.assertRaises(InterruptedError):
            stream.produce(src, digest, dest, mode="full", fast_full=True,
                           cancel=lambda: True)
        with self.assertRaisesRegex(ValueError, "study byte limit"):
            stream.produce(src, digest, dest, mode="full", fast_full=True,
                           budget=Budget(study_bytes=1))
        with src.open("r+b") as fp:
            fp.seek(1024)
            x = fp.read(1)
            fp.seek(1024)
            fp.write(bytes([x[0]^1]))
        with self.assertRaisesRegex(ValueError, "bank checksum mismatch"):
            stream.produce(src, digest, dest, mode="full", fast_full=True)
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.folder.glob("*.partial")))
        self.assertFalse((self.folder/".study-save.lock").exists())

    def test_s1_and_limits(self):
        source = self.folder / "one"
        dest = self.folder / "two"
        digest = store.write(source, {}, s1_reports())
        self.assertEqual(LIMITS, dict(compact=512*MIB, standard=1024*MIB, full=3072*MIB))
        plan = storage.migrate(source, digest, dest, preview=True)
        self.assertEqual(plan["libraryBytes"], source.stat().st_size)
        self.assertEqual(plan["mode"], "standard")
        for budget in (Budget(cache_bytes=128*MIB+1), Budget(library_bytes=1),
                       Budget(study_bytes=1), Budget(global_cache_bytes=2048*MIB+1)):
            with self.assertRaises(ValueError):
                storage.migrate(source, digest, dest, budget=budget)
        with patch("study.capacity.disk_usage") as disk:
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "disk"):
                storage.migrate(source, digest, dest)
        with self.assertRaises(InterruptedError):
            storage.migrate(source, digest, dest, cancel=lambda: True)
        with self.assertRaisesRegex(ValueError, "during write"):
            with publish(dest, "standard", 10, Budget(study_bytes=12)) as sink:
                sink.write(bytes(5))
        self.assertEqual(list(self.folder.iterdir()), [source])
        result = storage.migrate(source, digest, dest)
        with store.open_study(source, digest) as old, store.open_study(dest, result["manifestSha256"]) as new:
            self.assertEqual(old.page([], 0), new.page([], 0))
            self.assertTrue(new.verify())
        with self.assertRaises(FileExistsError):
            storage.migrate(source, digest, dest)

    def test_round_trip_all_modes_and_independent_replay(self):
        game = spot("50%,jam")
        game["ranges"] = [{"AcAd": 1, "QcQd": .75, "9sAs": .2},
                          {"AcAd": 1, "AhKh": .1, "KcKd": .5}]
        rlp = self.folder / "source.rlp"
        digest = fixture(rlp, game)
        legacy = self.folder / "two.rls"
        old = stream.produce_s2(rlp, digest, legacy)
        outputs = []
        quality = {}
        with store.open_study(legacy, old["manifestSha256"]) as baseline:
            for mode in LIMITS:
                dest = self.folder / mode
                if mode == "compact":
                    receipt = storage.migrate(legacy, old["manifestSha256"], dest, mode=mode)
                else:
                    receipt = stream.produce(rlp, digest, dest, mode=mode, verify_quality=True)
                    quality[mode] = receipt["quality"]
                self.assertLess(receipt["totalBytes"], 512*1024)
                self.assertEqual(receipt["archiveBytes"], dest.stat().st_size)
                outputs.append((dest, receipt["manifestSha256"]))
                with store.open_study(*outputs[-1]) as db:
                    self.assertTrue(db.verify())
                    self.assertTrue(db.verify_semantic())
                    self.assertEqual(db.summary([]), baseline.summary([]))
                    for card in ["2d", "Ac", "Qd"]:
                        path = [0, 0, card, 0, 0, "4h"]
                        expected = baseline.page(path, 0)
                        got = db.page(path, 0)
                        if mode == "full":
                            self.assertEqual(expected, got)
                        for x, y in zip(expected["rows"], got["rows"]):
                            self.assertEqual(x["ev"] is None, y["ev"] is None)
                            self.assertEqual(x["strategy"] is None, y["strategy"] is None)
                            if x["ev"] is not None:
                                self.assertAlmostEqual(x["ev"], y["ev"], delta=.001)
                    path = [0, 0, "2d", 0, 0, "4h"]
                    player = next(r["combo"] for r in db.page(path, 0)["rows"] if r["jointMass"])
                    dist = analysis.distribution(db, path, 0, "eq", [.25, .5, .75])
                    self.assertAlmostEqual(sum(b["share"] for b in dist["buckets"]), 1)
                    self.assertTrue(analysis.blockers(db, path, "AcAd")["excluded"])
                    parts = analysis.contributions(db, path, 0, player)
                    self.assertAlmostEqual(parts["nodeEv"], parts["totalEv"], delta=.001)
                    with self.assertRaises(InterruptedError):
                        analysis.contributions(db, path, 0, player, cancel=lambda: True)
                    with self.assertRaises(InterruptedError):
                        reports.chance(db, [0, 0], cancel=lambda: True)
                    self.assertLessEqual(db._blocks.used, 32*MIB)
                    self.assertEqual(len(reports.chance(db, [0, 0])["cards"]), 49)
        canonical = self.folder / "from-rlp"
        direct = stream.produce(rlp, digest, canonical, mode="compact")
        self.assertEqual(direct["manifestSha256"], outputs[0][1])
        self.assertEqual(canonical.read_bytes(), outputs[0][0].read_bytes())
        old_path, old_digest = outputs[-1]
        with patch("study.archive.source", side_effect=AssertionError):
            self.assertTrue(storage.save_once(rlp, digest, old_path, mode="full")["reused"])
            with self.assertRaises(ValueError):
                storage.save_once(rlp, "0"*64, old_path, mode="full")
        from .cross_check import cross_check
        cross_check(rlp, digest, old_path, old_digest, [0, 0, "2d"])
        result = audit(rlp, digest, outputs)
        for mode, q in quality.items():
            self.assertEqual(q["evBb"], result[mode]["ev"])
            self.assertEqual(q["brBb"], result[mode]["br"])
            self.assertAlmostEqual(q["halfPct"], result[mode]["nashConv"] * 5000 / game["pot"])
        self.assertEqual(result["full"]["ev"], result["source"]["ev"])
        self.assertEqual(result["full"]["br"], result["source"]["br"])
        viewer = self.folder / "physical.pyz"
        subprocess.run([sys.executable, "-B", "tools/study/pack.py", viewer, "--physical"], check=True)
        page = subprocess.check_output([sys.executable, "-B", viewer, *outputs[-1], "page",
                                        "--path", '[0,0,"2d",0,0,"4h"]'], cwd=self.folder)
        self.assertEqual(len(json.loads(page)["rows"]), 3)
        decoded = subprocess.check_output([sys.executable, "-B", viewer, *outputs[0], "evaluate"])
        self.assertEqual(json.loads(decoded)["br"], result["compact"]["br"])
        with store.open_study(*outputs[-1]) as db:
            with outputs[-1][0].open("r+b") as fp:
                fp.seek(10)
                b = fp.read(1)
                fp.seek(10)
                fp.write(bytes([b[0] ^ 1]))
            with self.assertRaises(ValueError):
                db.verify()

    def test_standard_deep_stack_precision(self):
        # With the original steps, a one-ULP river error of 0.0009765625 bb
        # survived both EV corrections and failed the independent audit.
        spec = spot("jam")
        spec["stack"] = 1_000_000
        source, output = self.folder/"deep.rlp", self.folder/"deep.rls"
        digest = fixture(source, spec)
        receipt = stream.produce(source, digest, output, mode="standard")
        archive = (output, receipt["manifestSha256"])
        result = audit(source, digest, [archive])["standard"]
        self.assertLessEqual(result["maxErrors"][2], .0005)
        self.assertLessEqual(result["maxErrors"][4], .0005)
        with store.open_study(*archive) as db:
            self.assertEqual(db.meta["strategyEncoding"], "river-positive-simplex/1")

    def test_standard_correction_units_by_layout(self):
        from . import codec
        from .capacity import directory
        from .physical import Physical

        source, output = self.folder/"small.rlp", self.folder/"small.rls"
        digest = fixture(source, spot("jam"), uniform=True)
        saved = stream.produce(source, digest, output, mode="standard")["manifestSha256"]
        with output.open("rb") as fp:
            obj, end, _ = directory(fp, saved)
        self.assertEqual(obj["layout"], "physical-3")
        # One negative tick each on the checked-down winner's EV, equity
        # and check EV. Use the same sparse frame to distinguish both readers.
        frame = codec.pack(struct.pack("<IIiIIiIIi", 1, 2, -1, 1, 2, -1, 1, 0, -1))
        for layout, ev, eq in [("physical", .00196, .000196),
                               ("physical-3", 2**-11, 2**-16)]:
            obj["layout"] = layout
            with patch("study.physical.directory", return_value=(obj, end, saved)), \
                    Physical(output, saved) as db:
                raw = db._blocks._raw
                block = raw((1, 1))
                code = block[:4+int.from_bytes(block[:4], "little")]
                with patch.object(db._blocks, "_raw", side_effect=lambda k: (
                        code+frame if k == (1, 1) else raw(k))):
                    _, values, actions = db._blocks._decode(1, 1)
                self.assertAlmostEqual(float(values[4]), 2-ev, delta=1e-7)
                self.assertAlmostEqual(float(values[6]), 1-eq, delta=1e-7)
                self.assertAlmostEqual(float(actions[0]), 2-ev, delta=1e-7)
        obj["storageMode"] = obj["meta"]["storageMode"] = "compact"
        with patch("study.physical.directory", return_value=(obj, end, saved)):
            with self.assertRaisesRegex(ValueError, "unknown Standard stream"):
                Physical(output, saved)

    def test_shared_policy_is_one_hop_and_authenticated(self):
        source = self.folder / "uniform.rlp"
        digest = fixture(source, spot("jam"), uniform=True)
        output = self.folder / "compact.rls"
        receipt = stream.produce(source, digest, output, mode="compact")
        with store.open_study(output, receipt["manifestSha256"]) as db:
            blocks = db._blocks
            self.assertTrue(blocks.adaptive)
            self.assertEqual(db.meta["strategyEncoding"], "river-positive-simplex/2")
            raw = blocks._raw
            ref = next(k for k in blocks.index if k[1] and raw(k)[:4] == bytes(4))
            data = raw(ref)
            owner = tuple(data[4:6])
            self.assertLess(blocks.index[owner][0], blocks.index[ref][0])
            self.assertNotEqual(raw(owner)[:4], bytes(4))
            blocks._decode(*ref)
            with patch.object(blocks, "_raw", side_effect=lambda k: (
                    bytes(4)+bytes(ref)+data[6:] if k == ref else raw(k))):
                with self.assertRaisesRegex(ValueError, "bad reference"):
                    blocks._decode(*ref)
            with patch.object(blocks, "_raw", side_effect=lambda k: (
                    data if k == owner else raw(k))):
                with self.assertRaisesRegex(ValueError, "invalid policy owner"):
                    blocks._decode(*ref)
            with output.open("r+b") as fp:
                fp.seek(blocks.index[owner][0])
                fp.write(bytes(4))
            with self.assertRaisesRegex(ValueError, "corrupt S3 block"):
                blocks._decode(*ref)

    def test_crash_recovery(self):
        target = self.folder / "result"
        target.write_bytes(b"preserve")
        program = ("from study.capacity import publish,Budget;import os,sys\n"
                   "with publish(sys.argv[1],'full',10,Budget()) as s: os._exit(7)")
        child = subprocess.run([sys.executable, "-B", "-c", program, self.folder / "next"])
        self.assertEqual(child.returncode, 7)
        self.assertTrue(recover(self.folder))
        self.assertFalse(recover(self.folder))
        self.assertEqual(list(self.folder.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b"preserve")

    def test_row_probability_and_joint_mass_contract(self):
        def s3(path, meta, nodes):
            return storage.save_rows(path, meta, nodes)["manifestSha256"]

        for writer in (store.write, s3):
            for index, mutate in enumerate((
                lambda n: n[0]["rows"][0][1].update(eq=1.2),
                lambda n: n[0]["rows"][0][1].update(jointMass=2.),
                lambda n: n[0].update(eq=[-.1, .5]),
                lambda n: n[0].update(absoluteReach=1.1),
            )):
                path = self.folder/f"{writer.__name__}-{index}.rls"
                nodes = s1_reports()
                mutate(nodes)
                with self.subTest(writer=writer.__name__, case=index):
                    with self.assertRaises(ValueError):
                        writer(path, {}, nodes)
                    self.assertFalse(path.exists())
            nodes = s1_reports()
            for node in nodes:
                node["rows"][0][1].update(reach=.5, opponentMass=6., jointMass=3.)
            path = self.folder/f"{writer.__name__}-valid.rls"
            with store.open_study(path, writer(path, {}, nodes)) as db:
                self.assertTrue(db.verify())

    def test_shared_physical_block_limit_rejects_before_publication(self):
        src, dst = self.folder/"x.rlp", self.folder/"x.rls"
        digest = fixture(src, spot("jam"))
        with patch("study.capacity.MAX_PHYSICAL_BLOCK_BYTES", 8, create=True):
            for fast in (False, True):
                with self.subTest(fast=fast):
                    dst = self.folder/f"x-{fast}.rls"
                    with self.assertRaisesRegex(ValueError, "physical block"):
                        stream.produce(src, digest, dst, mode="full", fast_full=fast)
                    self.assertFalse(dst.exists())
        self.assertFalse((self.folder/".study-save.lock").exists())
        dst = self.folder/"valid.rls"
        result = stream.produce(src, digest, dst, mode="full")
        with patch("study.capacity.MAX_PHYSICAL_BLOCK_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "physical block"):
                store.open_study(dst, result["manifestSha256"])

    def test_distinct_physical_verification_levels(self):
        from . import codec
        src, dst = self.folder/"x.rlp", self.folder/"x.rls"
        digest = fixture(src, spot("jam"), uniform=True)
        # Simulate an encoder returning a well-formed compressed frame of
        # the wrong size, with the writer's genuine digest.
        with patch("study.archive._front", return_value=codec.pack(b"")):
            result = stream.produce(src, digest, dst, mode="full")
        with store.open_study(dst, result["manifestSha256"]) as db:
            self.assertTrue(db.verify())
            self.assertRaises(ValueError, db.summary, [])
            self.assertRaisesRegex(ValueError, "wrong front block length", db.verify_semantic)

    def test_reuse_honors_requested_quality_and_cancellation(self):
        src, dst = self.folder/"x.rlp", self.folder/"x.rls"
        digest = fixture(src, spot("jam"))
        first = storage.save_once(src, digest, dst, mode="full")
        self.assertNotIn("quality", first)
        with self.subTest(request="cancel"):
            with self.assertRaises(InterruptedError):
                storage.save_once(src, digest, dst, mode="full", cancel=lambda: True)
        repeat = storage.save_once(src, digest, dst, mode="full", verify_quality=True)
        self.assertTrue(repeat["reused"])
        self.assertIn("quality", repeat)
        self.assertEqual(repeat["quality"]["method"], "physical-fp64/1")
        self.assertEqual(first["manifestSha256"], repeat["manifestSha256"])
        fresh = storage.save_once(src, digest, self.folder/"fresh.rls", mode="full",
                                  verify_quality=True)
        for key in ("evBb", "brBb", "nashConvBb", "halfPct"):
            self.assertEqual(repeat["quality"][key], fresh["quality"][key])
        with self.assertRaisesRegex(ValueError, "unexpected algorithm"):
            storage.save_once(src, digest, dst, mode="full", algorithm="other")


    def test_cancelled_physical(self):
        path = self.folder / "job.rlp"
        digest = fixture(path, spot("jam"))
        with self.assertRaises(InterruptedError):
            stream.produce(path, digest, self.folder / "out", cancel=lambda: True)
        self.assertEqual([path], list(self.folder.iterdir()))
