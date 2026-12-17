"""Half-width resident math/codec tests; opt-in hardware fixture stays tiny."""
from array import array
import ctypes as C
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from struct import iter_unpack, pack, unpack
from subprocess import run
import sys
from tempfile import TemporaryDirectory
import unittest

from audit import pointers, write_half_bank
from build import DLL
from fixtures import menus
from game import Game, HALF_MAX_ROUNDS, HERE, MAGIC, Tree, VERSION

def request(fixed=False):
    noop = [("", "")] * 2
    return dict(
        format=VERSION, board=["8h", "7d", "2c"], pot=1351, stack=9000,
        minBet=100, ranges=[{"KdAc": .125}, {"AhJs": .7}],
        streetMenus=menus([noop, noop, noop if fixed else [("50%", "")] * 2]),
    )

def invoke(args, expected):
    res=run([sys.executable,"-B",str(HERE/"worker.py"),*map(str,args)],capture_output=True,text=True,timeout=60)
    info=json.loads(res.stdout)
    if (res.returncode==0,info["ok"])!=(expected,expected):
        raise AssertionError((res.returncode,info,res.stderr))
    return info

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decode = C.CDLL(str(DLL)).expand_half
        cls.decode.argtypes = [C.c_void_p,C.c_void_p,C.c_uint]
        cls.decode.restype = C.c_int

    def test_codec_all_nonnegative_finite_encodings(self):
        raw=array("H",range(0x7C00)); dst=array("f",[0])*len(raw)
        self.assertTrue(self.decode(*pointers(raw,dst),len(raw)))
        self.assertEqual(list(dst),[x for (x,) in iter_unpack("<e",raw)])
        for v in [0x7C00,0x7C01,0x8000,0xBC00]:
            invalid=array("H",[v])
            self.assertFalse(self.decode(*pointers(invalid,dst),1))

    def test_byte_order_bank_split_and_invalid_inputs(self):
        half=pack("<4e",0,2**-24,.5,65504)
        prefix=pack("<2f",.12345,3.25)
        full=pack("<4f",0,2**-24,.5,65504)+prefix
        data=half+prefix
        reads=[]
        def read(offset,nbytes):
            reads.append((offset,nbytes)); return array("B",data[offset:offset+nbytes])
        out=BytesIO()
        self.assertEqual(write_half_bank(out,6,4,read,self.decode,lambda:None),sha256(full).hexdigest())
        self.assertEqual(out.getvalue(),full)
        self.assertEqual(reads,[(0,8),(8,8)])
        with self.assertRaisesRegex(ValueError,"layout"):
            write_half_bank(BytesIO(),6,3,read,self.decode,lambda:None)
        with self.assertRaisesRegex(ValueError,"short"):
            write_half_bank(BytesIO(),10,4,read,self.decode,lambda:None)
        bad=lambda off,n: array("B",pack("<2H",0,0x7C00))
        with self.assertRaisesRegex(ValueError,"invalid binary16"):
            write_half_bank(BytesIO(),2,2,bad,self.decode,lambda:None)

    def test_round_bound_and_plan(self):
        game=Game(request())
        normal, half=Tree(game),Tree(game,True)
        half.layouts(game.masks,game.cards)
        self.assertGreater(half.river_cells,0)
        self.assertTrue(all(cut%2==0 for _,cut,_,_ in half.infos))
        self.assertEqual(normal.estimate-half.estimate,2*half.river_cells)
        upper=0.0
        for r in range(1,HALF_MAX_ROUNDS+1):
            # The monotone upper bound uses the largest possible per-round
            # increment r. The existing archive's triangular guard remains valid.
            upper=unpack("<e",pack("<e",upper+r))[0]
            self.assertLessEqual(upper,r*(r+1)/2)
        self.assertEqual(upper,32800.0)
        with TemporaryDirectory() as d:
            p=Path(d)/"input.json";out=Path(d)/"policy.rlp"
            p.write_text(json.dumps(request()),encoding="utf8")
            a=invoke(["plan",p],True); b=invoke(["plan",p,"--river-average","binary16"],True)
            self.assertNotIn("averageStorage",a)
            self.assertEqual(b["fp32TableBytes"],a["fp32TableBytes"])
            self.assertEqual(b["residentTableBytes"],half.state)
            self.assertEqual(b["estimatedGpuBufferBytes"],half.estimate)
            invoke(["solve",p,out,"--river-average","binary16","--rounds",257],False)
            self.assertFalse(out.exists())

    @unittest.skipUnless(os.environ.get("RUN_CUDA_HALF")=="1","set RUN_CUDA_HALF=1 for the tiny dual-precision solve")
    def test_gpu_roundtrip_and_corruption(self):
        with TemporaryDirectory() as d:
            root=Path(d); p=root/"input.json"
            p.write_text(json.dumps(request()),encoding="utf8")
            full,half=[root/name for name in ("full.rlp","half.rlp")]
            vals=[]
            query=[{"kind":"action","index":0},{"kind":"action","index":0},{"kind":"deal","card":"Qs"},
                   {"kind":"action","index":0},{"kind":"action","index":0},{"kind":"deal","card":"2d"}]
            for path, flags in [(full,[]),(half,["--river-average","binary16"])]:
                j=invoke(["solve",p,path,"--rounds",8,"--cap",1073741824,*flags],True)
                self.assertTrue(j["policyValidated"])
                if flags:
                    self.assertEqual(j["averageStorage"],"river-binary16/1")
                    self.assertLess(j["gpu"]["state_bytes"],j["fp32TableBytes"])
                with path.open("rb") as f:
                    f.seek(-16,2); size=int.from_bytes(f.read(8),"little")
                    self.assertEqual(f.read(),MAGIC)
                    self.assertEqual(f.tell()-48-size,j["fp32TableBytes"]//2)
                manifest=j["manifestSha256"]
                invoke(["open",path,"--manifest",manifest],True)
                q=invoke(["query",path,json.dumps(query),"--manifest",manifest],True)
                vals.append((j,q))
            a,b=[j["gpu"] for j,_ in vals]
            self.assertAlmostEqual(a["bb_ev"],b["bb_ev"],places=3)
            self.assertAlmostEqual(a["half_pct"],b["half_pct"],places=3)
            pages=[q["page"] for _,q in vals]
            self.assertEqual(pages[0]["actions"],pages[1]["actions"])
            self.assertEqual(pages[0]["board"],pages[1]["board"])
            for u,v in zip(*(q["rows"] for q in pages),strict=True):
                self.assertEqual((u["combo"],u["reach"]),(v["combo"],v["reach"]))
                for x,y in zip(u["strategy"],v["strategy"],strict=True):
                    self.assertAlmostEqual(x,y,places=3)
            # Re-sign a bad metadata claim so this hits the consistency gate,
            # rather than only failing the trailer checksum.
            raw=half.read_bytes()
            end=len(raw)-48
            start=end-int.from_bytes(raw[-16:-8],"little")
            v=json.loads(raw[start:end]); v["summary"]["residentTableBytes"]+=2
            v=json.dumps(v,separators=(",",":")).encode()
            wrong=root/"wrong.rlp"
            wrong.write_bytes(raw[:start]+v+sha256(v).digest()+len(v).to_bytes(8,"little")+MAGIC)
            self.assertEqual(invoke(["open",wrong],False)["message"],"mixed bank metadata")
            print(f"tiny GPU paired: table bytes {a['state_bytes']} -> {b['state_bytes']}; "
                  f"EV {a['bb_ev']:.8f} -> {b['bb_ev']:.8f} bb; "
                  f"half-NashConv {a['half_pct']:.8f}% -> {b['half_pct']:.8f}%")
            with half.open("r+b") as f:
                x=f.read(1); f.seek(0); f.write(bytes([x[0]^1]))
            self.assertEqual(invoke(["open",half],False)["message"],"bank checksum mismatch")

if __name__=="__main__":
    unittest.main(verbosity=2)
