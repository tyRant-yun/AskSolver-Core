"""Host-only differential tests against the explicit pairwise Study oracle."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from study.evaluate import reports
from study.rlp import _reader, load
from study.store import open_study
from study.stream import produce
from study.stream_eval import evaluate
from study.test_evaluate import spot


def fixture(path, spec, *, uniform=False):
    reader = _reader(None)
    game = reader.Game(spec)
    tree = reader.Tree(game)
    tree.layouts(game.masks, game.cards)
    data = json.dumps(spec)
    summary = dict(inputSha256=sha256(data.encode()).hexdigest(), algorithm=reader.DCFR,
                   publicNodes=tree.nodes, handCounts=game.widths, fp32TableBytes=tree.state,
                   gpu=dict(rounds=20, nodes=tree.nodes), memory=dict(resident_samples=1),
                   policyValidated=True, quality="not-evaluated", contextVerified=True)
    rng = np.random.default_rng(751)
    banks = []
    with path.open("wb") as fp:
        for n in reader.bank_sizes(tree):
            bank = rng.integers(0, 1 if uniform else 5, n).astype("<f4").tobytes()
            banks.append(sha256(bank).hexdigest())
            fp.write(bank)
        manifest = dict(format=reader.FORMAT, outcome="complete", input=data,
                        banks=banks, summary=summary)
        return reader.write_manifest(fp, json.dumps(manifest).encode())


def positions(reader, game, tree):
    # Walk public edges independent of the producer's flattened descriptors.
    offsets = {}
    for section, start in ((tree.trunk, 0), (tree.group, tree.ntrunk)):
        offset = 0
        for i, node in enumerate(section, start):
            if node.kind == "d":
                offsets[i] = offset
                offset += game.widths[node.seat] * len(node.edges)
    paths = {}

    def visit(i, group, path, cards):
        j = i - tree.ntrunk if group else i
        node = (tree.group if group else tree.trunk)[j]
        paths[path] = (group, j, offsets.get(i))
        if node.kind == "c":
            for k, card in enumerate(cards):
                child = node.edges[k if group else 0][1]
                visit(child, group or k + 1, path + (reader.DECK[card],),
                      [c for c in cards if c != card])
        else:
            for k, (_, child) in enumerate(node.edges):
                visit(child, group, path + (k,), cards)

    visit(0, 0, (), game.cards)
    return paths


class StreamEvaluation(unittest.TestCase):
    def test_complete_three_street_oracle(self):
        spec = spot("jam")
        spec["streetMenus"]["flop"][0]["bet"] = "jam"
        spec["streetMenus"]["turn"][1]["bet"] = "jam"
        spec["pot"] = 201
        spec["ranges"] = [{"AcAd": 1, "9sAs": .5, "QcQd": .3},
                          {"AcAd": 1, "KcKd": .25, "AcKh": .5, "8h8s": .7}]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.rlp"
            manifest = fixture(path, spec)
            reader = _reader(None)
            with reader.open_session_archive(path) as fp:
                game, tree, _ = reader.metadata(fp, manifest)
                fp.seek(7)
                banks = {}
                for group, values, mix, ev in evaluate(fp, game, tree):
                    for x in (values, mix, ev):
                        self.assertTrue(x.flags.c_contiguous and x.dtype == "<f4" and np.isfinite(x).all())
                    banks[group] = values, mix, ev
            self.assertEqual(list(banks), [*range(1, 50), 0])
            paths = positions(reader, game, tree)
            self.assertEqual(len(paths), tree.nodes)
            seen_unused = False
            for report in reports(*load(path, manifest, max_nodes=25000)):
                path_key = tuple(report["path"])
                group, j, offset = paths.pop(path_key)
                values, mix, actions = banks[group]
                for s, rows in enumerate(report["rows"]):
                    for i, row in enumerate(rows):
                        c = i + (game.widths[0] if s else 0)
                        for k, key in enumerate(("ev", "eq")):
                            if row[key] is not None:
                                self.assertAlmostEqual(float(values[j, k, c]), row[key],
                                                       delta=1e-6, msg=(path_key, s, i, key))
                        if report["actor"] != s:
                            continue
                        k = len(report["actions"])
                        raw = mix[offset:offset + k*len(rows)].reshape(k, len(rows))[:, i]
                        if row["strategy"] is None:
                            self.assertFalse(raw.any())
                            continue
                        total = sum(map(float, raw))
                        for a, p in enumerate(row["strategy"]):
                            ix = offset + a * len(rows) + i
                            self.assertEqual(float(raw[a]) / total if total else 1/k, p)
                            if row["actionEv"] is not None:
                                expect = row["actionEv"][a]
                                seen_unused |= p == 0 and abs(expect) > 1e-5
                                self.assertAlmostEqual(float(actions[ix]), expect,
                                                       delta=1e-6, msg=(path_key, i, a))
            self.assertTrue(seen_unused)
            self.assertFalse(paths)

    def test_short_jam_when_only_tiny_opponent_is_compatible(self):
        # All accumulators zero, so every live action is uniform. AcKh
        # blocks AcAd and masks the tiny KcKd weight in a naive subtraction.
        spec = spot("50%")
        spec.update(stack=150, ranges=[{"AcAd": 1, "QcQd": 1},
                                      {"AcKh": 1, "KcKd": 2**-90}])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.rlp"
            digest = fixture(path, spec, uniform=True)
            archive = path.with_suffix(".rls")
            receipt = produce(path, digest, archive)
            # Check to 2d 2h, bet 100, short jam to 150. AA wins the
            # 500 cbb pot after calling 50. Folding pays zero.
            with open_study(archive, receipt["manifestSha256"]) as study:
                page = study.page([0, 0, "2d", 0, 0, "2h", 1, 2], 0)
                row = next(r for r in page["rows"] if r["combo"] == "AcAd")
                self.assertEqual(row["eq"], 1)
                self.assertEqual(row["ev"], 2.25)
                self.assertEqual(row["actionEv"], [0, 4.5])


    def test_valued_strategy_gate_preserves_stored_values_and_bounds_bank_owner(self):
        from unittest.mock import patch
        from weakref import ref
        from study import codec, physical, reports as views
        from study.replay import Replay
        from study.stream_reader import strategy_query
        from study.test_valued_strategy import projected
        with TemporaryDirectory() as folder:
            src = Path(folder) / "small.rlp"
            digest = fixture(src, spot("jam"), uniform=True)
            archive = src.with_suffix(".rls")
            pin = produce(src, digest, archive, mode="compact")["manifestSha256"]
            path = [0, 0, "2d", 0, 0, "2h"]
            with open_study(archive, pin) as db:
                want = views.range_report(db, path, 0)
                self.assertTrue(any(row["actionEv"] is not None for row in want["rows"]))
            # No oversized bank may be retained between requests. Only strategy
            # unshuffle is permitted; old combined front frames still decompress.
            with patch.object(physical, "_CACHE_BYTES", 1), open_study(archive, pin) as db:
                blocks = db._blocks
                decode, unshuffle, refs, keys = blocks._policy_decode, codec.unshuffle, [], []
                def policy_only(group, river):
                    self.assertTrue(all(r() is None for r in refs))
                    size = blocks.geometry[int(bool(group))][3][river]
                    def only_policy(data, dtype):
                        self.assertEqual(len(data), size*4)
                        return unshuffle(data, dtype)
                    with patch.object(codec, "unshuffle", side_effect=only_policy):
                        result = decode(group, river)
                    refs.append(ref(result))
                    keys.append((group, river))
                    return result
                with patch.object(blocks, "_policy_decode", side_effect=policy_only), \
                     patch.object(blocks, "_decode", side_effect=AssertionError("strategy value bank decode")), \
                     patch.object(Replay, "run", side_effect=AssertionError("strategy replay")):
                    self.assertEqual(strategy_query(db, "strategy-range", path), projected(want))
                self.assertEqual(len(keys), len(set(keys)))
                self.assertEqual(len(keys), 3)
                self.assertIsNone(blocks.temporary_policy)
                self.assertTrue(all(r() is None for r in refs))
                self.assertFalse(blocks.cache or blocks.policy_cache)
                with patch.object(blocks, "_decode", wraps=blocks._decode) as decode:
                    self.assertEqual(views.range_report(db, path, 0), want)
                    self.assertEqual(views.range_report(db, path, 0), want)
                    self.assertEqual(decode.call_count, 1)

    def test_lazy_archive_metadata_cannot_advertise_stored_value_reader(self):
        from io import BytesIO
        from study import policy_archive, policy_view
        from study.capacity import directory, MAGIC
        from study.store import _encode
        with TemporaryDirectory() as folder:
            src = Path(folder) / "small.rlp"
            digest = fixture(src, spot("jam"), uniform=True)
            archive = src.with_suffix(".rls")
            pin = policy_archive.save_rlp_policy(src, digest, archive)["manifestSha256"]
            # This is a valid independently authenticated test archive, not a
            # mutation of an open reader. Capability is a reader fact, not metadata.
            with archive.open("r+b") as fp:
                manifest, end, _ = directory(fp, pin)
                manifest["meta"]["valueReaderProtocol"] = "stored-values/1"
                data = _encode(manifest)
                pin = sha256(data).hexdigest()
                fp.seek(end)
                fp.write(data + bytes.fromhex(pin) + len(data).to_bytes(8, "little") + MAGIC)
                fp.truncate()
            with policy_archive.open_policy(archive, pin) as db:
                self.assertEqual(db.meta["valueReaderProtocol"], "stored-values/1")
                sink = BytesIO()
                policy_view.serve(db, "strategy", BytesIO(b'{"op":"meta"}\n{"op":"strategy-range"}\n{"op":"range"}\n'), sink)
                ready, meta, refusal, normal = [json.loads(line) for line in sink.getvalue().splitlines()]
                self.assertTrue(ready["ready"])
                self.assertNotIn("valueReaderProtocol", meta)
                self.assertEqual(meta["readerProtocol"], "chance-menu/1")
                self.assertIn("error", refusal)
                self.assertEqual(normal["node"]["valueStatus"], "deferred")
                self.assertEqual(db.meta["valueReaderProtocol"], "stored-values/1")


def load_tests(loader, tests, pattern):
    # Include the same gates in local discovery and the existing Study CI job.
    from . import s3_checks
    tests.addTests(loader.loadTestsFromModule(s3_checks))
    # Policy target changed production-facing producer/reader and recovery
    # contracts. Select actual affected host-only classes once; importing a
    # module's other test classes would silently duplicate the fixed gate.
    for name in ("study.test_gpu_policy_frozen.NativePolicyDirect",
                 "study.test_gpu_policy_worker.PolicyWorker",
                 "study.test_current_policy.CurrentPolicy",
                 "study.test_policy_views.FixedPolicyViews",
                 "study.test_frozen_source_contract.FrozenSourceContract",
                 "study.test_policy_lock.RiverPolicyLock",
                 "study.test_policy_projection.PolicyProjection",
                 "study.test_policy_hybrid.HybridTests"):
        tests.addTests(loader.loadTestsFromName(name))
    return tests
