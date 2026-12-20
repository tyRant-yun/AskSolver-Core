"""CPU-only checks for the ART8 E6M9 format and synthetic accumulation error."""
from hashlib import sha256
import math
from pathlib import Path
import struct
import unittest

import state


KERNELS = Path(__file__).resolve().parents[2] / "cuda" / "worker" / "kernels"
U32 = struct.Struct("<I")
F32 = struct.Struct("<f")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def pack(x, threshold):
    """Host simulation of FP32 store, including overflow detection."""
    bits = U32.unpack(F32.pack(abs(f32(x)) + 2**-30))[0]
    magnitude = (bits + threshold - state.BIAS) >> 14
    if not 0 <= magnitude < 32768:
        raise OverflowError
    return magnitude | (0x8000 if math.copysign(1, x) < 0 else 0)


def unpack(code):
    bits = state.BIAS + ((code & 32767) << 14)
    value = f32(F32.unpack(U32.pack(bits))[0] - 2**-30)
    return -value if code >> 15 else value


def drift(step, phase, average, term):
    # A scalar with constant input drives the late-round sub-ULP failure.
    # Compare to an unquantized FP64 recurrence, separate from game quality.
    ref = quantized = 0.0
    for t in range(1, 1601):
        if average:
            discount = ((t-1) / t) ** 3
            ref = ref * discount + term
            updated = f32(f32(quantized * f32(discount)) + term)
        else:
            discount = t**1.5 / (t**1.5 + 1)
            ref = (ref + term) * discount
            updated = f32(f32(quantized + term) * f32(discount))
        threshold = (step * t + phase) % 16384
        quantized = unpack(pack(updated, threshold))
    return abs(quantized / ref - 1)


class StateTest(unittest.TestCase):
    def test_all_codes_and_word_boundaries(self):
        raw = struct.pack("<65536H", *range(65536))
        decoded = state.decode(raw, 65536)
        for code, x in enumerate(decoded):
            self.assertEqual(x, unpack(code))
            self.assertEqual(code, pack(x, 0))
            self.assertEqual(code, pack(x, 16383))
        self.assertEqual(decoded[1], 2**-39)
        self.assertGreater(decoded[32767], 2**33)
        self.assertEqual([state.words(n) for n in range(6)], [1, 1, 1, 2, 2, 3])
        for n in range(6):
            self.assertEqual(state.decode(raw[:2*n], n), decoded[:n])
            self.assertEqual(state.decode(raw[:4*state.words(n)], n), decoded[:n])
        with self.assertRaises(ValueError):
            state.decode(bytes(4), 3)

    def test_store_error_and_overflow(self):
        for x in (0, 1e-15, 1e-10, -0.137, 0.731, -65537, 4e5, 6e8, -1.3e10):
            for threshold in (0, 16383):
                y = unpack(pack(x, threshold))
                self.assertLessEqual(abs(x-y), (abs(x) + 2**-30) * (2**-9 + 2**-21))
        for x in (2**34, -2**34, math.inf, -math.inf, math.nan):
            with self.assertRaises(OverflowError):
                pack(x, 0)

    def test_drift(self):
        nearest = drift(0, 8192, False, 1)
        self.assertGreater(nearest, .25)
        print(f"positive regret nearest-threshold drift: {nearest:.6%}")
        phases = [n * state.ARITY_STEP + i * state.ACTION_STEP
                  for n in range(2, 7) for i in range(n)]
        for average, step in ((False, state.REGRET_STEP), (True, state.AVERAGE_STEP)):
            self.assertEqual(math.gcd(step, 16384), 1)
            worst = max(drift(step, phase, average, term)
                        for phase in phases for term in (1, 0.13, 0.00017))
            print(f"{'average' if average else 'regret'} max drift: {worst:.6%}")
            self.assertLess(worst, .02)

    def test_image_scope(self):
        for path in KERNELS.glob("*.ptx"):
            if path.stem != "packed":
                self.assertEqual(state.image(path), state.w3_discount.image(path))
        code = state.image(KERNELS / "packed.ptx")
        self.assertEqual(code.count(b"st.global.u16 "), 2)
        self.assertNotIn(b"f16.", code)
        print("packed PTX SHA-256", sha256(code).hexdigest())


if __name__ == "__main__":
    unittest.main()
