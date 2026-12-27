"""Bounded source admission for exact physical archives, single and paired."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
from hashlib import sha256

from study import compact, policy_archive, policy_lock_cli, policy_lock, policy_views
from study.test_compact import FRAME
from study.test_policy_archive import PolicyPrototype
from node_lock import __main__ as paired_cli
from node_lock import contract

MIB = 1 << 20
EXCEEDED = policy_views.ResourceBudgetExceeded


class WindowBudget(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        _, _, src = PolicyPrototype.cpu_spool(self)
        path = self.folder / "policy.rls"
        digest = policy_archive.save_policy(FRAME, src, path, {})["manifestSha256"]
        _, tree = compact.geometry(FRAME)
        self.args = SimpleNamespace(archive=path, digest=digest, source_nodes=tree.nodes, memory_bytes=300*MIB)
        self.index = int.from_bytes(path.read_bytes()[-16:-8], "little")
        self.base = 256*MIB + 16*self.index
        self.templates = len(tree.trunk) + len(tree.group)
        self.expected = self.base + 1024*self.templates
        self.assertLess(self.expected+20*MIB, self.args.memory_bytes)
        self.assertGreater(self.base+tree.nodes*1024, self.args.memory_bytes)
        root = [0,0,"2c",0,0,"3c",0]
        with policy_archive.open_policy(path,digest) as db:
            info = db.policy_summary(root)
            live = next(x for x in db.policy_page(root,1)["rows"] if x["jointMass"])
            self.single = dict(studyId=digest,root=root,path=root,mode="equilibrium",rounds=3,
                               rule=dict(kind="manual",rows={live["combo"]:{"check":.3}}))
            self.paired = dict(**self.single,paired=dict(
                version="node-lock/2", policySha256=db.meta["provenance"]["policySha256"],
                actor=1,actions=info["actions"],extra=[],observe=[],targetPctPot=.1))
        self.enterContext(mock.patch.object(policy_views,"_host_room",return_value=3<<30))

    def query(self, paired=False, solve=False):
        op = "solve" if solve else "preview"
        if paired:
            return paired_cli.execute(self.args,dict(plan=self.paired,action=op))
        opts = dict(output=str(self.folder/"derived.rls")) if solve else {}
        return policy_lock_cli.run(self.args,dict(**self.single,action=op,**opts))

    def test_checkpoint_and_cancellation_leave_original_unmodified(self):
        from io import StringIO
        with mock.patch.object(policy_lock_cli,"perf_counter",side_effect=[.1,.3,1.2,1.3,2.9]), \
             mock.patch("sys.stderr",new_callable=StringIO) as stream:
            checkpoint=policy_lock_cli.worker_progress()
            self.assertEqual([checkpoint() for _ in range(4)],[False]*4)
            self.assertEqual(stream.getvalue(),"lock-progress/1 1\nlock-progress/1 2\n")
        before=sha256(self.args.archive.read_bytes()).digest()
        with self.assertRaises(InterruptedError):
            paired_cli.execute(self.args,dict(plan=self.paired,action="solve"),cancel=lambda: True)
        target=self.folder/"interrupted.rls"
        request=dict(self.single,action="solve",output=str(target),rounds=80)
        with self.assertRaisesRegex(InterruptedError,"constrained solve cancelled"):
            policy_lock_cli.run(self.args,request,cancel=mock.Mock(side_effect=[False]*40+[True]))
        self.assertFalse(target.exists())
        self.assertEqual(sha256(self.args.archive.read_bytes()).digest(),before)

    def test_shared_template_admitted_before_small_window_and_no_mutation(self):
        before = sha256(self.args.archive.read_bytes()).digest()
        for paired in (False,True):
            with self.subTest(paired=paired):
                first = self.query(paired)["cost"]
                self.assertEqual(first["estimatedReaderBytes"], self.expected)
                self.assertEqual(first, self.query(paired, True)["cost"])
                self.assertEqual(before,sha256(self.args.archive.read_bytes()).digest())

    def test_authenticate_counts_and_enforce_limits_before_oversized_allocations(self):
        for paired in (False, True):
            for stage, budget in (("reader-index",self.base-1),("reader-template",self.expected-1),
                                  ("window",self.expected+MIB)):
                self.args.memory_bytes = budget
                for solving in (True, False):
                    with self.subTest(stage=stage,paired=paired,solving=solving), self.assertRaises(EXCEEDED) as error:
                        self.query(paired,solving)
                    self.assertEqual(error.exception.detail["stage"],stage)
                    self.assertGreater(error.exception.detail["required"],error.exception.detail["limit"])
                    self.assertFalse((self.folder/"derived.rls").exists())
        self.args.memory_bytes=300*MIB
        self.args.source_nodes-=1
        for paired in (False,True):
            with self.assertRaisesRegex(ValueError,"(node|source)"):
                self.query(paired)
        with self.assertRaises(EXCEEDED) as cause:
            policy_lock._cost(1,(5,5),1,1,4)
        self.assertEqual(cause.exception.detail["stage"],"window")

    def test_measured_report_shape_and_user_memory_override(self):
        from node_lock import wire
        import json
        # Former width-only rule rejected even a single observation. Byte
        # bounds account for actor-only actions, not both private ranges.
        point = dict(actor=0,actions=["check","bet-to:5000"])
        reports = [point]
        cap = wire.estimate([326,621],reports,[{**point,"rows":{"AdKd":{}}}])
        self.assertLess(cap,960*1024)
        self.assertGreater(wire.estimate([326,621],reports*2,[]),960*1024)
        report=self.query(True,True)
        data=wire.envelope(report,plain_limit=1)
        self.assertEqual(data["rowEncoding"],"node-lock-rows/1")
        unpacked=json.loads(json.dumps(data["result"]))
        for node in unpacked["nodes"]:
            for key in wire.VIEWS:
                node[key]["rows"]=[[dict(zip(wire.FIELDS,r,strict=True)) for r in seat]
                                   for seat in node[key]["rows"]]
        self.assertEqual(unpacked,report)
        self.assertEqual(wire.envelope(report),dict(result=report))
        # The same tree is admitted at a sufficient explicit grant and
        # refused a single byte below the measured window requirement.
        cost=policy_lock._cost(900,(9,1300),8,1,3<<30)
        self.assertGreater(cost["estimatedBytes"],1<<30)
        self.assertRaises(EXCEEDED,policy_lock._cost,900,(9,1300),8,1,cost["estimatedBytes"]-1)
        self.args.memory_bytes=4<<30
        self.assertEqual(self.query()["cost"]["estimatedReaderBytes"],self.expected)

    def test_distinct_work_units_and_one_more_than_limit(self):
        for case,stage in [((100,(500,501),2,1,1<<30),"window-pairs"),
                           ((8,(230,290),1,9000,1<<30),"pair-rounds"),
                           ((1001,(5,5),2,1000,1<<30),"node-rounds")]:
            with self.subTest(stage=stage), self.assertRaises(EXCEEDED) as e:
                policy_lock._cost(*case)
            self.assertEqual(e.exception.detail["stage"],stage)
        fake=SimpleNamespace(_game=SimpleNamespace(widths=[100,100]))
        with mock.patch.object(contract,"count",return_value=contract.Size(nodes=10,terminals=5,first=100)):
            with self.assertRaises(EXCEEDED) as e:
                contract.estimate(fake, SimpleNamespace(index=0,board=[]), 4096, [], 1<<30)
            self.assertEqual(e.exception.detail["stage"],"paired-work")
