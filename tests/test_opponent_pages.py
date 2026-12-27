"""Every nearby inspection remains identical to a separate full preview."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from node_lock import opponent
from node_lock import __main__ as cli
from tests.test_node_lock import make_study
from tests.test_opponent import request, rule


class Pages(TestCase):
    def test_two_axes_and_forced_ancestor_match_fresh_recompile(self):
        db = make_study(self, "2c,7d,Jh,9s", ["-", "0/5000/-/-/-", "0/5000,7500/-/-/-"], 200)
        r = rule(filter="all", change=.73, method="points")
        r.pop("path")
        p = request(db, r, scales=(0., .2, .5, 1.), path=(0, 0, "3d"))
        p["rule"]["inspect"].update(index=3)
        for width in (24, 1):
            with self.subTest(width=width), patch.object(opponent, "PAGE", width):
                def fresh(plan, pages=None):
                    v = opponent.preview(db, plan, memory_bytes=512 << 20, pages=pages)
                    return {k: x for k, x in v.items() if k not in ("classifyMs", "buildMs")}

                pages = []
                original = deepcopy(p)
                current = fresh(p, pages)
                self.assertEqual(p, original)
                self.assertEqual(current, fresh(p))
                self.assertEqual({a["axis"] for a in pages},
                                 {"siteOffset", "offset"} if width == 1 else {"siteOffset"})
                for extra in pages:
                    plan = deepcopy(p)
                    plan["rule"]["inspect"][extra["axis"]] = extra["start"]
                    self.assertEqual(extra["start"], width)
                    self.assertEqual(extra["result"], fresh(plan))
                    self.assertEqual(extra["result"]["constraintSha256"], current["constraintSha256"])

    def test_additional_pages_cannot_break_primary_wire_limit(self):
        result = {"cost": {"estimatedArchiveBytes": 1000}}
        item = {"axis": "siteOffset", "start": 1, "result": dict(result)}
        v = json.loads(cli.pack(result, [deepcopy(item)]))
        self.assertEqual(v["nearby"][0]["result"]["cost"], result["cost"])
        self.assertEqual(v["nearby"][0]["result"]["workerMs"], 0.)
        item["result"]["padding"] = "x"*cli.MAX_RESULT
        self.assertEqual(json.loads(cli.pack(result, [item])), {"result": result})
