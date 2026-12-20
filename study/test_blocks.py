"""Boundary, integrity and failed-publication checks without a GPU."""
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .blocks import Blocks, GROUPS, FLOATS, write


class StreamingArchive(unittest.TestCase):
    def test_spanning_slice_and_damage_after_cache_fill(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "stream.rls"
            empty = array("f")
            dense = array("f", range(FLOATS + 3))
            banks = ((g, dense if g == 1 else empty, empty, empty) for g in GROUPS)
            digest = write(dest, {"source": "fixture"}, banks)
            with self.assertRaises(ValueError):
                Blocks(dest, "0" * 64)
            with self.assertRaises(FileExistsError):
                write(dest, {}, ())
            db = Blocks(dest, digest)
            try:
                self.assertEqual(db.read(1, "values", FLOATS - 2, 5), dense[-5:])
                self.assertTrue(db.verify())
                with self.assertRaises(ValueError):
                    db.read(1, "values", FLOATS, 4)
                with dest.open("r+b") as fp:
                    fp.seek(12)
                    b = fp.read(1)
                    fp.seek(12)
                    fp.write(bytes([b[0] ^ 1]))
                with self.assertRaises(ValueError):
                    db.verify()
            finally:
                db.close()

    def test_interrupted_bank_never_published(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "broken.rls"
            def broken():
                yield 1, array("f", [1]), array("f"), array("f")
                raise InterruptedError()
            with self.assertRaises(InterruptedError):
                write(dest, {}, broken())
            self.assertFalse(list(Path(folder).iterdir()))
