
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import reader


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
