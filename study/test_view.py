"""Protocol checks with the archive and report interfaces simulated."""

from contextlib import nullcontext
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from study import view


class ViewTest(unittest.TestCase):
    def setUp(self):
        self.db = SimpleNamespace(meta={"label": "河牌"}, verify=Mock(return_value=True),
                                  page=Mock(return_value={"rows": [], "ev": [0, None]}))
        self.other = object()
        self.open_study = Mock(side_effect=lambda path, _: nullcontext(
            {"first": self.db, "second": self.other}[path]))
        self.reports = Mock(spec=("node", "hand", "range_report", "chance", "chance_menu", "compare"))
        for operation in ("node", "hand", "range_report", "chance", "chance_menu", "compare"):
            getattr(self.reports, operation).return_value = {"report": operation}
        self.enterContext(patch.object(view, "Study", self.open_study))
        self.enterContext(patch.object(view, "reports", self.reports))

    def invoke(self, *args, requests=b""):
        output = BytesIO()
        sink = Mock(wraps=output)
        with (patch.object(view.sys, "stdin", SimpleNamespace(buffer=BytesIO(requests))),
              patch.object(view.sys, "stdout", SimpleNamespace(buffer=sink))):
            code = view.main(["first", "digest", *args])
        raw = output.getvalue()
        messages = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(sink.flush.call_count, len(messages))
        return code, messages, raw

    def test_cli_operation_routing(self):
        path = [0, "Qh"]
        for op, report, extra, expected_args in (
            ("node", "node", [], (self.db, path)),
            ("hand", "hand", ["--seat", "1", "--combo", "AcAd"], (self.db, path, 1, "AcAd")),
            ("range", "range_report", ["--seat", "1"], (self.db, path, 1)),
            ("chance", "chance", [], (self.db, path)),
            ("chance-menu", "chance_menu", [], (self.db, path)),
            ("compare", "compare", ["--other", "second", "digest2"],
             (self.db, self.other, path)),
        ):
            with self.subTest(op=op):
                code, result, _ = self.invoke(op, "--path", json.dumps(path), *extra)
                self.assertEqual((code, result), (0, [{"report": report}]))
                getattr(self.reports, report).assert_called_once_with(*expected_args)
        code, result, _ = self.invoke("page", "--seat", "1", "--start", "100")
        self.assertEqual((code, result), (0, [{"rows": [], "ev": [0, None]}]))
        self.db.page.assert_called_once_with([], 1, 100)
        code, result, _ = self.invoke("verify")
        self.assertEqual((code, result), (0, [{"verified": True}]))
        self.db.verify.assert_called_once_with()
        code, result, raw = self.invoke("meta")
        self.assertEqual((code, result), (0, [{"label": "河牌"}]))
        self.assertIn("河牌".encode(), raw)

    def test_cli_errors_are_json(self):
        for args in (("unsupported",), ("page", "--path", "[true]"),
                     ("page", "--path", "[[0]]"), ("page", "--path", '["../file"]'),
                     ("page", "--path", "[0.0]"), ("serve", "--path", "null"),
                     ("page", "--start", "-1"), ("page", "--seat", "2"),
                     ("hand", "--combo", "AcAc"), ("hand",)):
            with self.subTest(args=args):
                code, result, _ = self.invoke(*args)
                self.assertEqual(code, 1)
                self.assertEqual(len(result), 1)
                self.assertEqual(set(result[0]), {"error"})
        self.open_study.assert_not_called()

    def test_serve_rejects_bad_requests_and_recovers(self):
        bad_lines = [
            b"",
            b"\xff",
            b'{"op":"meta","op":"verify"}',
            b'{"op":"page","start":NaN}',
            b'{"op":"page","start":1e999}',
            b'{"op":"page","seat":true}',
            b'{"op":"page","path":[-1]}',
            b'{"op":"page","path":[{}]}',
            b'{"op":"serve"}',
            b'{"op":"compare","other":["unexpected","digest"]}',
            b" " * (view._MAX_LINE * 2),
        ]
        valid_lines = [b'{"op":"page","path":[]}', b'{"op":"compare"}', b'{"op":"meta"}']
        code, result, _ = self.invoke(
            "serve", "--other", "second", "digest2",
            requests=b"\n".join(bad_lines + valid_lines))
        self.assertEqual(code, 0)
        self.assertEqual(result[0], {"ready": True})
        self.assertEqual(result[1 + len(bad_lines):],
                         [{"rows": [], "ev": [0, None]}, {"report": "compare"}, dict(self.db.meta, readerProtocol="chance-menu/1")])
        for error in result[1:1 + len(bad_lines)]:
            self.assertEqual(set(error), {"error"})
        self.assertEqual(self.open_study.call_args_list,
                         [call("first", "digest"), call("second", "digest2")])
        self.reports.compare.assert_called_once_with(self.db, self.other, [])

    def test_serve_needs_preopened_comparison_and_recovers_from_query_error(self):
        self.db.page.side_effect = [KeyError((9,)), {"ev": float("inf")}, {"rows": []}]
        code, result, _ = self.invoke(
            "serve", requests=b'{"op":"compare"}\n' + b'{"op":"page","path":[9]}\n' * 3)
        self.assertEqual(code, 0)
        self.assertEqual(result[0], {"ready": True})
        self.assertEqual(result[-1], {"rows": []})
        self.assertEqual([set(error) for error in result[1:-1]], [{"error"}] * 3)
        self.open_study.assert_called_once_with("first", "digest")
        self.reports.compare.assert_not_called()

    def test_failed_secondary_open_closes_primary_before_ready(self):
        first = MagicMock()
        self.open_study.side_effect = [first, OSError("unavailable")]
        code, result, _ = self.invoke("serve", "--other", "second", "digest2")
        self.assertEqual(code, 1)
        self.assertEqual(result, [{"error": "archive or stream I/O failed"}])
        first.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
