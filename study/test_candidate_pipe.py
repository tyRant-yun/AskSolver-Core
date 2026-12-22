"""Early native rejections must survive both buffered and unbuffered writes."""
from types import SimpleNamespace
from unittest import TestCase, mock

from . import candidate


class WorkerInput(TestCase):
    def invoke(self, output, broken=None, status=1):
        args = SimpleNamespace(exe="unused", bits=16, threads=1, memory="auto",
                               symmetry="iso", time_ms=1000, target=1, interval=1, audit=False)
        with mock.patch.object(candidate.subprocess, "Popen") as spawn:
            proc = spawn.return_value.__enter__.return_value
            proc.stdin.__enter__.return_value = proc.stdin
            proc.stdin.write.return_value = 8
            if broken == "write":
                proc.stdin.write.side_effect = BrokenPipeError()
            if broken == "close":
                proc.stdin.__exit__.side_effect = BrokenPipeError()
            proc.stdout = output
            proc.wait.return_value = status
            return candidate.worker(args, b"x" * 8, ".", 0, lambda **kw: None)

    def test_desktop_plan_without_audit_option(self):
        args = SimpleNamespace(action="plan", mode="full", output=candidate.Path("unused.rls"),
                               library=None, library_bytes=1024, archive_bytes=None,
                               rounds=10, bits=16)
        with mock.patch.object(candidate, "plan") as plan:
            candidate.run(args, b"frame", lambda **event: None)
        self.assertFalse(plan.call_args.args[0].audit)

    def test_rejection_precedes_pipe_error(self):
        for message, code in (("memory-limit: commit", "memory"),
                              ("memory-limit: cannot attach process to job", "memory-guard"),
                              ("thread-limit", "thread-limit"),
                              ("argument outside bounds", "arguments")):
            for when in ("write", "close", None):
                with self.subTest(message=message, when=when), self.assertRaisesRegex(
                        candidate.Failure, "^" + code + "$"):
                    self.invoke([f'Error: "{message}"'.encode()], when)

    def test_truncated_request_is_never_accepted(self):
        with self.assertRaisesRegex(candidate.Failure, "^worker-pipe$"):
            self.invoke([b"compact/2 bits=16 admitted=true"], "close", 0)

    def test_memory_rejection_with_census_is_a_plan(self):
        census, _ = self.invoke([b"compact/2 bits=16 admitted=false",
                                 b'Error: "memory-limit: ram"'])
        self.assertEqual(census["admitted"], "false")
