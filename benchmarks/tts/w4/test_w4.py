"""Fail-closed cases for the public data, no GPU or external dependencies."""
import copy
import json
import unittest

from verify import HERE, paired, verify
from analyze import attribution, weights, swing
from plot import chart
from root_review import compare


class PublicEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE/"results/measurements.json").read_bytes())

    def test_recompute(self):
        self.assertEqual(verify(HERE/"results"),self.data)

    def test_root_offset_and_blocking(self):
        old,new=[[1,0],[0,1]],[[0,1],[1,0]]
        root=compare(old,new,[1,1])
        self.assertEqual((root["aggregate_tv"],root["weighted_hand_tv"]),(0,1))
        self.assertEqual(compare(old,new,[3,1])["aggregate_tv"],.5)

    def test_time_weights_and_seats(self):
        for gamma in (2,3,4):
            w = weights(224,gamma)
            self.assertAlmostEqual(sum(w[192:]),sum(i**gamma for i in range(193,225)) /
                                    sum(i**gamma for i in range(1,225)))
        w = weights(224,30,768)
        self.assertAlmostEqual(w[-2]/w[-1],(223/224)**(30-5*223/768))
        self.assertAlmostEqual(sum(w),1)
        for rows in self.data["panel"].values():
            for row in rows:
                delta = sum(swing(row)["delta"])
                curve = {p["rounds"]:p["half_pct"] for p in row["curve"]}
                self.assertAlmostEqual(delta,curve[224]-curve[192],delta=2e-5)

    def test_plot_and_accounting(self):
        self.assertEqual(chart(self.data).encode(), (HERE/"results/elapsed.svg").read_bytes())
        for rows in self.data["panel"].values():
            d=attribution(rows)
            if d is not None:
                self.assertAlmostEqual(d["total_s"],d["rounds_s"]+d["rate_s"]+d["other_s"])

    def test_omitted_or_reordered(self):
        rows = self.data["panel"]["Qs9s4h"]
        for sample in (rows[:-1], rows[::-1]):
            with self.assertRaisesRegex(ValueError,"ABBA"):
                paired(sample,"Qs9s4h")

    def test_false_success(self):
        rows = copy.deepcopy(self.data["panel"]["8h7d2c"])
        rows[1]["passed"] = not rows[1]["passed"]
        with self.assertRaisesRegex(ValueError,"stop or quality"):
            paired(rows,"8h7d2c")

    def test_wrong_curve_or_tts(self):
        for k in ("curve","tts_s","input_sha256"):
            rows = copy.deepcopy(self.data["panel"]["Qs9s4h"])
            if k == "curve":
                rows[2][k].pop(0)
            elif k == "tts_s":
                rows[2][k] -= 5
            else:
                rows[2][k] = self.data["panel"]["8h7d2c"][0][k]
            with self.assertRaises(ValueError):
                paired(rows,"Qs9s4h")

    def test_wrong_kernel_or_strategy(self):
        for k in ("launches","sha256"):
            rows = copy.deepcopy(self.data["fixed"])
            rows[1]["reach"][k] = 0
            with self.assertRaisesRegex(ValueError,"reach coverage"):
                paired(rows,"Qs9s4h",True)
        rows = copy.deepcopy(self.data["fixed"])
        rows[1]["strategy"] = "0"*64
        with self.assertRaisesRegex(ValueError,"policy or payoff"):
            paired(rows,"Qs9s4h",True)


if __name__=="__main__":
    unittest.main()
