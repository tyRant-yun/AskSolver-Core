
import io
import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import reader
from game import ALGORITHM, DCFR, DELAYED, FORMAT, VERSION, STREETS, Game, Tree


class ArchiveMetadata(unittest.TestCase):
    def test_footer_bytes(self):
        data = b'{"format":"riverline-resident-policy/1"}'
        digest = sha256(data)
        fp = io.BytesIO()
        self.assertEqual(reader.write_manifest(fp, data), digest.hexdigest())
        self.assertEqual(
            fp.getvalue(),
            data + digest.digest() + len(data).to_bytes(8, "little") + b"RLFP32V1",
        )

    def test_reopen_legacy_and_research_metadata(self):
        spec = dict(
            format=VERSION, board=["2c", "3c", "4c"], pot=200, stack=9000, minBet=100,
            ranges=[{"AsAh": 1}, {"KsKh": 1}],
            streetMenus={s: [{"bet": "", "raise": ""}] * 2 for s in STREETS},
        )
        raw = json.dumps(spec)
        game = Game(spec)
        tree = Tree(game)
        tree.layouts(game.masks, game.cards)
        banks = [bytes(4 * n) for n in reader.bank_sizes(tree)]
        for algorithm, delay, rounds, accepted in (
            (ALGORITHM, None, 512, True),
            (ALGORITHM, None, 513, False),
            (DELAYED, 512, 4096, True),
            (DELAYED, 512, 512, False),
            (DELAYED, False, 512, False),
            (DCFR, 0, 4096, True),
            (DCFR, 1, 4096, False),
            (DCFR, 0, 4097, False),
        ):
            with self.subTest(algorithm=algorithm, delay=delay, rounds=rounds):
                summary = dict(
                    inputSha256=sha256(raw.encode()).hexdigest(), algorithm=algorithm,
                    publicNodes=tree.nodes, handCounts=game.widths, fp32TableBytes=tree.state,
                    gpu=dict(rounds=rounds, nodes=tree.nodes),
                    memory=dict(resident_samples=1),
                    policyValidated=True, quality="not-evaluated", contextVerified=True,
                )
                if delay is not None:
                    summary["schedule"] = dict(delay=delay)
                manifest = json.dumps(dict(
                    format=FORMAT, outcome="complete", input=raw, summary=summary,
                    banks=[sha256(bank).hexdigest() for bank in banks],
                )).encode()
                digest = sha256(manifest)
                fp = io.BytesIO(b"".join(banks) + manifest + digest.digest()
                                + len(manifest).to_bytes(8, "little") + b"RLFP32V1")
                if accepted:
                    g, t, opened = reader.metadata(fp, digest.hexdigest())
                    self.assertEqual(opened["algorithm"], algorithm)
                    self.assertEqual(reader.query(fp, g, t, [], 0)["rows"][0]["strategy"], [1.0])
                else:
                    with self.assertRaisesRegex(ValueError, "inconsistent archive"):
                        reader.metadata(fp, digest.hexdigest())


class ReaderSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.archive = Path(self.tmp.name) / "fixture.rlp"
        self.archive.write_bytes(b"fixture")
        self.args = SimpleNamespace(archive=self.archive, manifest="a" * 64)

    def test_load_once_and_recover_invalid_query(self):
        data = b'{"id":"one","path":[],"start":0}\n'
        data += b'{"id":"bad","path":[],"start":true}\n'
        data += b'{"id":"two","path":[],"start":100}\n'
        result = []
        handles = []

        def metadata(fp, expected):
            self.assertEqual(expected, self.args.manifest)
            handles.append(fp)
            return None, None, {"manifestSha256": expected}

        def query(fp, game, tree, path, offset):
            self.assertIs(fp, handles[0])
            return {"offset": offset}

        with patch.object(reader, "metadata", side_effect=metadata) as opened:
            with patch.object(reader, "query", side_effect=query) as queried:
                reader.serve(self.args, io.BytesIO(data), result.append)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(queried.call_count, 2)
        self.assertTrue(handles[0].closed)
        self.assertEqual(result[0]["event"], "ready")
        self.assertEqual(result[1]["page"]["offset"], 0)
        self.assertEqual(result[2]["code"], "invalid-query")
        self.assertEqual(result[3]["page"]["offset"], 100)

    def test_wrong_manifest_has_no_ready(self):
        output = []
        with patch.object(reader, "metadata", side_effect=ValueError("unexpected manifest")):
            with self.assertRaisesRegex(ValueError, "unexpected manifest"):
                reader.serve(self.args, io.BytesIO(b""), output.append)
        self.assertEqual(output, [])

    def test_oversize_terminates_session(self):
        output = []
        with patch.object(reader, "metadata", return_value=(None, None, {})):
            with self.assertRaisesRegex(ValueError, "oversize"):
                reader.serve(self.args, io.BytesIO(b"X" * 8192 + b"\n"), output.append)
        self.assertEqual([item["event"] for item in output], ["ready"])

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_windows_session_protects_file(self):
        with reader.open_session_archive(self.archive) as open_file:
            self.assertEqual(open_file.read(), b"fixture")
            with self.assertRaises(PermissionError):
                self.archive.open("r+b")
            with self.assertRaises(PermissionError):
                self.archive.rename(self.archive.with_suffix(".other"))
        self.archive.rename(self.archive.with_suffix(".other"))


if __name__ == "__main__":
    unittest.main()
