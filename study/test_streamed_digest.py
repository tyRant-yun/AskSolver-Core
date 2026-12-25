"""Exercise the stream scanner on *real*, semantically readable physical blocks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from study import parallel_full
from study.store import open_study
from study.test_evaluate import spot
from study.test_stream_eval import fixture

class StreamedDigest(unittest.TestCase):
    def test_digest_complete_at_exact_and_partial_chunk_boundaries(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        src, dst = root/"f.rlp", root/"f.rls"
        receipt = parallel_full.save(src, fixture(src, spot("jam")), dst, workers=1)
        with open_study(dst, receipt["manifestSha256"]) as db:
            pos, n, _ = db._blocks.index[1, 1]
            for chunk in (1, max(1, n-1), n):
                with self.subTest(chunk=chunk), patch("study.physical._HASH_CHUNK", chunk):
                    self.assertTrue(db.verify())
        with dst.open("r+b") as f:
            f.seek(pos+n-1)
            byte = f.read(1)[0]
            f.seek(pos+n-1)
            f.write(bytes([byte ^ 1]))
        with open_study(dst, receipt["manifestSha256"]) as db, patch("study.physical._HASH_CHUNK", 5):
            with self.assertRaisesRegex(ValueError, "corrupt S3 block"):
                db.verify()
