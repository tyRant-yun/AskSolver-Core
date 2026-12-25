"""Regression for valued S3 scratch reuse. All policies are generated fixtures."""
import struct
import unittest
import numpy as np
from . import codec
from .store import _check


def reference(ref, actual, unit, limit):
    """Original exact correction encoder, retained as a differential oracle."""
    delta = np.rint((ref-actual)/unit)
    indices = np.flatnonzero(delta)
    changes = delta.flat[indices]
    _check(np.all(np.abs(changes)<2**31), "correction overflow")
    actual.flat[indices] += changes*unit
    error=float(np.max(np.abs(ref-actual), initial=0))
    _check(error<=limit, "value precision exceeds limit")
    distance=np.diff(indices, prepend=0).astype("<u4")
    return struct.pack("<I",len(indices))+codec.shuffle(distance)+codec.shuffle(changes.astype("<i4")), error


class ValueCodecScratch(unittest.TestCase):
    def test_wire_and_correction_exact_for_supported_steps(self):
        rng=np.random.default_rng(1225)
        for step,limit in (*codec.LEGACY_CORRECTIONS,*codec.STANDARD_CORRECTIONS):
            for count in (0,1,19,40961):
                reference_value=rng.normal(0,1,count).astype("<f4")
                raw=reference_value+(rng.normal(0,.01,count)).astype("<f4")
                if count:
                    raw[::3]=reference_value[::3]
                for strided in (False,True):
                    storage1=np.empty(count*2 if strided else count,"<f4")
                    storage2=np.empty_like(storage1)
                    left=storage1[::2] if strided else storage1
                    right=storage2[::2] if strided else storage2
                    left[:]=raw
                    right[:]=raw
                    expected=reference(reference_value,left,step,limit)
                    got=codec.corrections(reference_value,right,step,limit)
                    self.assertEqual(got,expected)
                    np.testing.assert_array_equal(left,right)
    def test_reject_invalid_corrections(self):
        with self.assertRaisesRegex(ValueError,"correction overflow"):
            codec.corrections(np.array([1e18],"<f4"),np.array([0],"<f4"),.00196,.001)
