"""Run with python -B research/test_verify.py."""
import unittest
from verify import load, verify


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.w4, self.w5, self.w6 = load()

    def reject(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            verify(self.w4, self.w5, self.w6)

    def test_missing_dense_check(self):
        self.w5["dense"]["A1"]["curve"].pop(10)
        self.reject("schedule")

    def test_wrong_reach(self):
        self.w6["branch"][0]["current"]["node_mass"] *= .5
        self.reject("branch mass")

    def test_missing_query(self):
        self.w6["pairs"]["Qs9s4h"]["dynamic"]["query_s"] = 0
        self.reject("query boundary")

    def test_incomplete_replay(self):
        self.w6["graph"][1]["state"]["reg"] = "0" * 64
        self.reject("state or value")


if __name__ == "__main__":
    unittest.main()
