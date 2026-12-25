"""Small host-only native-average research fixture. No GPU training."""
from array import array
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import accumulate
import ctypes
import json
import os
import unittest
import sys
from time import perf_counter

import numpy as np

import audit
import e6m9
import export_fast
import packed_native as native
import reader
import resident_layout as layout
from game import Game, Tree
from test_resident_layout import fixture


class Pulls:
    def __init__(self,train):
        rng=np.random.default_rng(1225)
        self.raw=[np.linspace(0,1,train.units[0],dtype="<f4").tobytes()]
        choices=np.array([0,1,2,7,511,512,2000,5000,10000,15000],"<u2")
        for n,*_ in train.infos:
            words=e6m9.words(n)
            codes=rng.choice(choices,size=2*words).astype("<u2")
            codes[n:]=0
            self.raw.append(codes.tobytes())
        self.calls=[]

    def __call__(self,k,words):
        self.calls.append((k,words));assert len(self.raw[k])==4*words
        return self.raw[k]


def data(shared=True):
    spec=fixture()
    if not shared:spec["ranges"][0]["AdKd"]-=.00000001
    game=Game(spec);physical=Tree(game)
    train=layout.prepare(game,physical,True,True,auto_layout=True,auto_compact=True)
    return json.dumps(spec,separators=(",", ":")).encode(),game,physical,train


class DummyExpand: pass
class MappingOnly:
    lib=type("Lib",(),{"expand_average":DummyExpand()})()


def physical_payload(fp,game,physical,train,pulls):
    """Old physical export scatter: real prebuilt native DLL if available,
    otherwise a separate Python implementation using existing scatter maps.
    """
    dll=os.getenv("ASKSOLVER_NATIVE_FIXTURE_DLL")
    if dll:
        class Device:
            def pull(self,k,words):
                result=array("f");result.frombytes(pulls(k,words));return result
        solver=type("Solver",(),{"avg":list(range(len(pulls.raw))),"e":Device()})()
        ranks=type("Ranks",(),{"lib":ctypes.CDLL(dll)})()
        ranks.lib.valid_bank.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        return export_fast.write(fp,game,physical,train,ranks,solver,lambda:None,64)
    decoder=export_fast.Decoder(game,train,MappingOnly())
    hashes=[]
    for group,n in enumerate(audit.bank_sizes(physical)):
        if not group:
            expanded=pulls(0,n)
        else:
            index=group-1;k=decoder.orbit.indices[index] if decoder.orbit else index
            size=train.infos[k][0];raw=pulls(k+1,e6m9.words(size))
            values=np.frombuffer(e6m9._table(),"<f4")[np.frombuffer(raw,"<u2",count=size)]
            if decoder.orbit and (game.cards[index]!=decoder.orbit.cards[k] or k in getattr(train,"rivers",{})):
                runs,order=decoder.mapping(index,k);output=np.empty(n,"<f4")
                for dst,src,start,width,arity,pitch in runs:
                    for a in range(int(arity)):
                        output[dst+a*width:dst+(a+1)*width]=values[src+a*pitch+order[start:start+width]]
                expanded=output.tobytes()
            else:expanded=values.tobytes()
        assert len(expanded)==4*n
        hashes.append(sha256(expanded).hexdigest());fp.write(expanded)
    return hashes


def rewrite_manifest(path,mutate):
    raw=path.read_bytes();size=int.from_bytes(raw[-16:-8],"little")
    start=len(raw)-native.FOOTER-size;m=json.loads(raw[start:start+size]);mutate(m)
    body=native._json(m);pin=sha256(body).digest()
    dst=path.with_name(path.stem+"-tampered.native")
    dst.write_bytes(raw[:start]+body+pin+len(body).to_bytes(8,"little")+native.MAGIC)
    return dst,pin.hex()



def physical_decision(fp,tree,bases,group,i,n):
    # Independent old archive raw row extraction before normalization.
    seat=n.seat;width=tree.widths[seat];arity=len(n.edges)
    if group:
        _,_,maps,inv=tree.infos[group-1];slot=tree.keys[i]
        off,packed=maps[seat][2*slot:2*slot+2];ordinal,pitch=divmod(packed,65536)
        inverse=inv[seat][ordinal*width:(ordinal+1)*width]
    else:
        off,pitch,inverse=n.offset,width,range(width)
    fp.seek((bases[group]+off)*4)
    words=np.frombuffer(fp.read(4*arity*pitch),"<u4")
    return [None if j==65535 else [int(words[a*pitch+j]) for a in range(arity)] for j in inverse]
class NativePacked(unittest.TestCase):
    def test_exact_native_query_and_bounded_pulls(self):
        for shared in (True,False):
            with self.subTest(shared=shared),TemporaryDirectory() as folder:
                path=Path(folder);frame,game,physical,train=data(shared)
                pull=Pulls(train);estimate=native.requirements(physical,train)
                archive=path/"frozen.native"
                r=native.write(archive,frame,game,physical,train,pull,rounds=64,build_sha256="a"*64,chunk_bytes=256)
                self.assertEqual(archive.stat().st_size,r["archiveBytes"])
                self.assertEqual(r["plannedArchiveBytes"],r["archiveBytes"])
                self.assertEqual(pull.calls,[(k,len(b)//4) for k,b in enumerate(pull.raw)])
                self.assertEqual(r["policyReadbackBytes"],estimate["nativeAverageBytes"])
                self.assertEqual(r["policyReadbackBytes"],train.state//2)
                self.assertEqual(r["representativePulls"],len(train.infos))
                self.assertEqual(len(train.infos),36 if shared else 49)
                old=path/"physical-fixture.rlp";pull.calls.clear()
                with old.open("wb") as fp:physical_payload(fp,game,physical,train,pull)
                self.assertEqual(len(pull.calls),50)
                bases=list(accumulate(audit.bank_sizes(physical),initial=0))
                self.assertEqual(old.stat().st_size,physical.state//2)
                with native.NativePolicy(archive,r["manifestSha256"]) as new,old.open("rb") as fp:
                    self.assertEqual(new.bytesRead,0)
                    self.assertEqual(new.query([]),reader.query(fp,game,physical,[],0))
                    self.assertLess(new.bytesRead,new.meta["nativeAverageBytes"])
                    root=physical.trunk[0];raw=new.raw_decision(0,0,root)
                    self.assertEqual([list(map(int,np.asarray(row,"<f4").view("<u4"))) for row in raw],physical_decision(fp,physical,bases,0,0,root))
                    selected={}
                    for i,n in enumerate(physical.group,physical.ntrunk):
                        if n.kind=="d":selected.setdefault((n.card,n.seat),(i,n))
                    for group in range(1,50):
                        for key in [(-1,0),(-1,1),(0,0),(1,1),(15,0),(30,1),(47,0)]:
                            if key not in selected:continue
                            i,n=selected[key]
                            got=new.strategy(group,i,n);expected=reader.strategy(fp,physical,bases,group,i,n)
                            self.assertEqual(got,expected,(group,key))
                            raw=new.raw_decision(group,i,n)
                            bits=[None if row is None else list(map(int,np.asarray(row,"<f4").view("<u4"))) for row in raw]
                            self.assertEqual(bits,physical_decision(fp,physical,bases,group,i,n))
                            dense=new.decision(group,i,n).reshape(len(n.edges),physical.widths[n.seat]).T.view("<u4")
                            expected_dense=[row if row is not None else [0]*len(n.edges) for row in bits]
                            np.testing.assert_array_equal(dense,np.asarray(expected_dense,"<u4"))
                            for a,b in zip(raw,expected,strict=True):
                                self.assertEqual(a is None,b is None)
                                if a is not None and sum(a)>0:self.assertEqual([x>0 for x in a],[x>0 for x in b])
                    A={"kind":"action","index":0}
                    for turn,river in [("3c","4d"),("3d","4c"),("Ac","Ad"),("Ad","Ac")]:
                        deal=lambda c:{"kind":"deal","card":c}
                        for steps in ([A,A,deal(turn)],[A,A,deal(turn),A,A,deal(river)]):
                            self.assertEqual(new.query(steps),reader.query(fp,game,physical,steps,0))
                    self.assertTrue(new.verify_all());self.assertLessEqual(new.cache_bytes,native.MAX_CACHE_BYTES)
                self.assertEqual(set(p.name for p in path.iterdir()),{"physical-fixture.rlp","frozen.native"})

    def test_reject_invalid_map_identity_corrupt_chunk_cancel_and_no_overwrite(self):
        with TemporaryDirectory() as folder:
            path=Path(folder);frame,game,physical,train=data();a=path/"frozen.native";pull=Pulls(train)
            r=native.write(a,frame,game,physical,train,pull,rounds=64,build_sha256="b"*64,chunk_bytes=256);pin=r["manifestSha256"]
            with self.assertRaisesRegex(ValueError,"unexpected native manifest"):native.NativePolicy(a,"0"*64)
            for mutate,pattern in [(lambda m:m.update(mappingSha256="0"*64),"geometry/mapping"),
                (lambda m:m["trainingLayout"].update(turnGroups=49),"layout description"),
                (lambda m:m["banks"][0]["chunks"][0].update(bytes=1),"invalid native chunk"),
                (lambda m:m.update(mappingImplementationSha256="0"*64),"mapping implementation")]:
                changed,digest=rewrite_manifest(a,mutate)
                with self.assertRaisesRegex(ValueError,pattern):native.NativePolicy(changed,digest)
            original=a.read_bytes()
            with a.open("r+b") as fp:
                fp.seek(len(native.MAGIC));x=fp.read(1);fp.seek(len(native.MAGIC));fp.write(bytes([x[0]^1]))
            with native.NativePolicy(a,pin) as db:
                self.assertEqual(db.bytesRead,0)
                with self.assertRaisesRegex(ValueError,"chunk checksum mismatch"):db.query([])
            a.write_bytes(original)
            # Untouched corrupt data cannot be claimed fully verified by a lazy root.
            with native.NativePolicy(a,pin) as db:
                last_bank=len(db.offsets)-1;last_offset=db.offsets[last_bank][-1]
            with a.open("r+b") as fp:
                fp.seek(last_offset);x=fp.read(1);fp.seek(last_offset);fp.write(bytes([x[0]^1]))
            with native.NativePolicy(a,pin) as db:
                db.query([])
                with self.assertRaisesRegex(ValueError,"chunk checksum mismatch"):db.verify_all()
            a.write_bytes(original)
            with self.assertRaisesRegex(ValueError,"destination exists"):native.write(a,frame,game,physical,train,pull,rounds=64,build_sha256="b"*64)
            self.assertEqual(a.read_bytes(),original)
            out=path/"cancel.native";attempt=Pulls(train)
            def poll():
                if len(attempt.calls)>=2:raise InterruptedError("cancelled fixture")
            with self.assertRaises(InterruptedError):native.write(out,frame,game,physical,train,attempt,rounds=64,build_sha256="b"*64,poll=poll)
            self.assertFalse(out.exists());self.assertFalse(list(path.glob("*.partial")))
            broken=Pulls(train);broken.raw[1]=b"\x01\x80"+broken.raw[1][2:]
            with self.assertRaisesRegex(ValueError,"invalid native average"):native.write(out,frame,game,physical,train,broken,rounds=64,build_sha256="b"*64)
            self.assertFalse(out.exists());self.assertFalse(list(path.glob("*.partial")))
            with self.assertRaisesRegex(ValueError,"capacity"):native.write(out,frame,game,physical,train,pull,rounds=64,build_sha256="b"*64,max_bytes=1)
            self.assertFalse(out.exists());self.assertFalse(list(path.glob("*.partial")))
            expected=native.mapping_digest(game,physical,train)
            _,_,maps,_=train.infos[0]; maps[0][0] ^= 1
            with self.assertRaisesRegex(ValueError,"changed after preflight"):
                native.write(out,frame,game,physical,train,pull,rounds=64,build_sha256="b"*64,expected_mapping_sha256=expected)
            self.assertFalse(out.exists());self.assertFalse(list(path.glob("*.partial")))


def benchmark():
    # Explicit synthetic-only no-device probe. Both writes are temporary;
    # the old reference has no footer or fsync, so timings are not comparable.
    for shared in (True,False):
        with TemporaryDirectory() as folder:
            path=Path(folder);frame,game,physical,train=data(shared);pull=Pulls(train)
            mapping=native.mapping_digest(game,physical,train);started=perf_counter()
            receipt=native.write(path/"source.native",frame,game,physical,train,pull,rounds=64,
                build_sha256="e"*64,expected_mapping_sha256=mapping)
            elapsed=perf_counter()-started;new_pulls=len(pull.calls);pull.calls.clear();started=perf_counter()
            with (path/"physical.rlp").open("wb") as fp:physical_payload(fp,game,physical,train,pull)
            old_elapsed=perf_counter()-started;old_bytes=sum(words*4 for _,words in pull.calls)
            with native.NativePolicy(path/"source.native",receipt["manifestSha256"]) as db:
                started=perf_counter();db.query([]);root_ms=(perf_counter()-started)*1000;root_bytes=db.bytesRead
                started=perf_counter();db.query([{"kind":"action","index":0},{"kind":"action","index":0},{"kind":"deal","card":"3c"}])
                turn_ms=(perf_counter()-started)*1000
                print(json.dumps(dict(shared=shared,nodes=physical.nodes,oldOracle="native-dll" if os.getenv("ASKSOLVER_NATIVE_FIXTURE_DLL") else "python-scatter",
                    nativeBytes=receipt["nativeAverageBytes"],archiveBytes=receipt["archiveBytes"],physicalPayload=(path/"physical.rlp").stat().st_size,
                    oldPulls=len(pull.calls),oldPullBytes=old_bytes,nativePulls=new_pulls,nativePullBytes=receipt["policyReadbackBytes"],
                    writerSeconds=elapsed,physicalReferenceSeconds=old_elapsed,rootQueryMs=root_ms,rootReadBytes=root_bytes,
                    turnQueryMs=turn_ms,totalReadBytes=db.bytesRead,plan=native.requirements(physical,train))))


if __name__=="__main__":
    if sys.argv[1:]==["--benchmark"]:benchmark()
    else:unittest.main()
