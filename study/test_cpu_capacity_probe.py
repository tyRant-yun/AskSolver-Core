"""Focused public geometry and pinned zero-round worker witness."""
import hashlib
import os
from pathlib import Path
import unittest

from . import cpu_capacity_probe as c
from .test_compact import FRAME


class CapacityContract(unittest.TestCase):
    def test_frame_conversion_only_changes_header(self):
        self.assertEqual(c.normalize(FRAME.replace(b"riverline-flop-capacity/1", b"riverline-current/2")), FRAME)
        for bad in (FRAME.replace(b"\n", b"\r\n"), FRAME + b"\n",
                    FRAME.replace(b"200", b"20\t0", 1), FRAME.rstrip(b"\n")):
            with self.assertRaises(ValueError):
                c.normalize(bad)


@unittest.skipUnless(os.environ.get("COMPACT_STUDY_EXE"), "requires pinned native binary")
class NativeCapacity(unittest.TestCase):
    def test_representatives_frozen_bytes_and_no_training(self):
        worker = Path(os.environ["COMPACT_STUDY_EXE"]).resolve()
        with worker.open("rb") as fp:
            pin = hashlib.file_digest(fp, "sha256").hexdigest()
        with self.assertRaisesRegex(ValueError, "binary pin"):
            c.probe(worker, "0"*64, FRAME, 1, "iso", "256", 10)
        quotes = {}
        for mode in ("iso", "full"):
            _, _, native = c.probe(worker, pin, FRAME, 1, mode, "256", 10)
            report = c.audit(FRAME, native, mode, 1, 1 << 40)
            quotes[mode] = report
            self.assertEqual(report["publicNodes"], 87967)
            self.assertEqual(report["physicalFrozenBytes"], 997888)
            self.assertGreater(report["physicalForcedFrozenCells"], 0)
            for bits in (8,16,32):
                precision = report["precision"][str(bits)]
                for mode in ("compact","standard","full"):
                    legacy, packed = precision["modes"][mode], precision["nativePackedModes"][mode]
                    self.assertEqual(legacy["spoolBytes"], report["physicalFrozenBytes"])
                    self.assertEqual(packed["spoolBytes"], report["physicalFrozenCells"]*(bits//8))
                    self.assertGreater(packed["nativeSpoolDecodeBytes"], 0)
                    self.assertEqual(legacy["trainBytes"], packed["trainBytes"])

            self.assertTrue(all(report["precision"][str(bits)]["nativeAdmitted"] for bits in (8,16,32)))
            self.assertLess(report["precision"]["8"]["residentNativeBytes"], report["precision"]["16"]["residentNativeBytes"])
            self.assertLess(report["precision"]["16"]["residentNativeBytes"], report["precision"]["32"]["residentNativeBytes"])
            with self.assertRaisesRegex(ValueError, "census mismatch"):
                c.audit(FRAME, dict(native, cells=int(native["cells"])+1), mode, 1, 1 << 40)
        self.assertEqual((quotes["iso"]["board"]["turns"], quotes["iso"]["board"]["rivers"]), (36,1429))
        self.assertEqual((quotes["full"]["board"]["turns"], quotes["full"]["board"]["rivers"]), (49,2352))
        self.assertLess(quotes["iso"]["board"]["cells"], quotes["full"]["board"]["cells"])
        self.assertEqual(quotes["full"]["board"]["cells"], quotes["iso"]["fullPhysicalNonforcedCells"])
        self.assertEqual(quotes["iso"]["board"]["rankEntryFieldBytes"], 83984)
        self.assertEqual(quotes["full"]["board"]["rankEntryFieldBytes"], 138368)


if __name__ == "__main__":
    unittest.main()
