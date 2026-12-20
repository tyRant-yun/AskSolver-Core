"""Offline checks of the distributable evidence, including negative controls."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from verify import verify

DATA = Path(__file__).parent/"results"


class Review(unittest.TestCase):
    def test_published_data(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify(DATA)

    def test_modified_summary(self):
        edits = [
            ("cap", lambda d: d["jobs"][2].update(passed=True)),
            ("training", lambda d: d["jobs"][0].update(train_s=.001)),
            ("query", lambda d: d["jobs"][0].update(query_s=0)),
            ("quality", lambda d: d["jobs"][1]["audit"].update(half_pct=0)),
            ("points", lambda d: d["jobs"][4]["curve"].pop(1)),
            ("micro", lambda d: d["events"][0].update(reference_us=1)),
            ("proof", lambda d: d["proof"]["cases"].pop()),
        ]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"input.json").write_bytes((DATA/"input.json").read_bytes())
            for name,edit in edits:
                data=json.loads((DATA/"measurements.json").read_bytes())
                edit(data)
                (path/"measurements.json").write_text(json.dumps(data),encoding="utf-8")
                with self.subTest(name=name), self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                    verify(path)


if __name__=="__main__":
    unittest.main()
