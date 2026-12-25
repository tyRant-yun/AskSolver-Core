"""Exact policy codec vectors captured before the uniform/pure shortcut."""
import hashlib
from itertools import combinations
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from cuda.worker.game import DECK
from . import codec, compact
from .test_compact import FRAME

EXPECTED={
 ("compact-v2","uniform"):"35cb387d6d1505dae4c42b6f0f926b841174e4cba72a1186f46784e3acaebf46",
 ("compact-v2","pure"):"dcc3438b03982220b0a2d7e4bf15fbf23e22b736923a69542a1d3635da1f6744",
 ("compact-v2","near-pure"):"d80376b8f2d1ccbc21fd02459aeccf62e102f254535907bf47709bb1080f123c",
 ("compact-v2","mixed"):"0171f8d78967edaabc320692ec44941e051e2316b86bcc0015143e4d3c45ea32",
 ("standard","uniform"):"35cb387d6d1505dae4c42b6f0f926b841174e4cba72a1186f46784e3acaebf46",
 ("standard","pure"):"24d978b5a36c500613f5b8f9916ec94f04c89ffc149a363fa958248a0caad5d2",
 ("standard","near-pure"):"dd8f77c5e9108fd5bdd81d4a1f7cbe8733181b7934d93458893f6c8db1275f1c",
 ("standard","mixed"):"1acf689b6c57f158b64d7d11998add79756bf136ace133265a624a3a5a2f5725",
}


class PolicyShortcut(TestCase):
    def test_wire_and_decoded_bits_preserve_uniform_pure_near_pure_and_mixed(self):
        rng=np.random.default_rng(1225)
        combos=["".join(x) for x in combinations(
            (c for c in DECK if c not in ("Jh","9d","2d")),2)]
        lines=FRAME.decode().splitlines()
        lines[5]=",".join(combos[i]+":1" for i in rng.choice(len(combos),256,replace=False))
        lines[6]=",".join(combos[i]+":1" for i in rng.choice(len(combos),384,replace=False))
        g,_=compact.geometry(("\n".join(lines)+"\n").encode())
        replay=SimpleNamespace(game=g,flop=sum(1<<c for c in g.board),
                               hands=np.array([*g.masks[0],*g.masks[1]],"<u8"))
        rng=np.random.default_rng(74308)
        nodes=np.zeros((1024,8),"<i4")
        nodes[:,0]=ord("d")
        nodes[:,1]=np.arange(1024)%2
        nodes[:,5]=3
        size=3*sum(g.widths)*512
        for pattern in ("uniform","pure","near-pure","mixed"):
            raw=np.zeros(size,"<f4")
            start=0
            for n in nodes:
                w=g.widths[n[1]]
                v=raw[start:start+3*w].reshape(3,w)
                start+=3*w
                if pattern=="uniform":
                    v[:]=rng.integers(0,5,w)
                elif pattern=="pure":
                    i=rng.integers(0,3,w)
                    v[i,np.arange(w)]=rng.integers(1,5,w)
                elif pattern=="near-pure":
                    i=rng.integers(0,3,w)
                    v[i,np.arange(w)]=1.
                    v[(i+1)%3,np.arange(w)]=np.float32(1e-20)
                else:
                    v[:]=rng.integers(0,5,(3,w))
            for mode in ("compact-v2","standard"):
                with self.subTest(mode=mode,pattern=pattern):
                    values=raw.copy()
                    data,_=codec.policy(replay,1,1,nodes,values,mode)
                    self.assertEqual(hashlib.sha256(data+values.tobytes()).hexdigest(),
                                     EXPECTED[mode,pattern])
