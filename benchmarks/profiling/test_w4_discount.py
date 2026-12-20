"""CPU checks for the isolated DCFR gamma=4 PTX image."""

import math
import unittest
from unittest.mock import patch

import w4_discount as variant
import w3_discount as w3
from test_w3_discount import average


class Discount(unittest.TestCase):
    def test_two_update_sites_only(self):
        self.assertEqual(variant.ALGORITHM, "alternating-dcfr-1.5-0-4-f32/1")
        self.assertEqual(variant.WORKER, w3.WORKER)
        self.assertEqual(variant.UPDATES, w3.UPDATES)
        changed = set()
        for path in sorted((variant.WORKER / "kernels").glob("*.ptx")):
            with self.subTest(module=path.name):
                before = w3.image(path)
                after = variant.image(path)
                self.assertEqual(after, variant.image(path))
                if path.stem in variant.UPDATES:
                    changed.add(path.stem)
                    squared_twice = w3.BASE + b"\n " + w3.SQUARE
                    self.assertEqual(after.count(squared_twice), 1)
                    self.assertEqual(after.replace(squared_twice, w3.CUBIC), before)
                else:
                    self.assertEqual(after, before)
        self.assertEqual(changed, {"packed", "resident-river-cfr-plus"})

    def test_fp32_recurrence(self):
        for name in variant.UPDATES:
            code = variant.image(variant.WORKER / "kernels" / (name + ".ptx"))
            for values in ([1], [1, 0, 0], [0, 0, 1], [0.25, 1, 0, 0.5] * 96):
                n = len(values)
                expected = math.fsum(v * (i / n)**4 for i, v in enumerate(values, 1))
                with self.subTest(module=name, rounds=n):
                    self.assertTrue(math.isclose(average(code, values), expected, rel_tol=3e-6))

    def test_rejects_invalid_image_and_wrong_entry(self):
        path = variant.WORKER / "kernels" / "packed.ptx"
        code = w3.image(path)
        name = variant.UPDATES[path.stem][0].encode("ascii")
        entry = b".visible .entry " + name + b"("
        bad_images = [
            code.replace(w3.CUBIC, b""),
            code + w3.CUBIC,
            code.replace(entry, b".visible .entry wrong("),
            code.replace(w3.CUBIC, b"") + w3.CUBIC,
        ]
        for bad in bad_images:
            with patch.object(variant, "_cubic_image", return_value=bad):
                with self.assertRaises(ValueError):
                    variant.image(path)
        with patch.object(w3, "_baseline_image", return_value=b"corrupt"):
            with self.assertRaises(ValueError):
                variant.image(path)
        with self.assertRaises(FileNotFoundError):
            variant.image(path.with_name("missing.ptx"))


if __name__ == "__main__":
    unittest.main()
