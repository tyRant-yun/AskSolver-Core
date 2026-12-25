"""Experimental avg-only archive of native GPU E6M9 representatives.

No CUDA initialization, no physical-policy spool, and no S3 compatibility claim.
The caller owns the trained device and supplies a synchronous `pull(bank, words)`.
The reader authenticates a pinned manifest and only the chunks it actually uses.
"""
from collections import OrderedDict
from hashlib import sha256
from math import fsum, isfinite
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import shutil
import sys

import numpy as np

import e6m9
import resident_layout as layout
import reader
from game import Game, Tree, check, exact, loads, round_limit

FORMAT = "research-gpu-packed-native/1"
PRODUCER = "gpu-average-representative/1"
MAPPING = "deterministic-physical-to-native/1"
MAGIC = b"RLPNAT01"
CHUNK_BYTES = 1 << 20
MANIFEST_LIMIT = 4 << 20
MAX_CHUNKS = 16384
MAX_CACHE_BYTES = 4 << 20
FOOTER = 48


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def mapping_implementation():
    """Research pin, not a promise of cross-version mapping compatibility."""
    h = sha256()
    for name in ("game.py", "e6m9.py", "resident_layout.py", "reader.py", "packed_native.py"):
        h.update(name.encode()+b"\0")
        h.update(sha256(Path(__file__).with_name(name).read_bytes()).digest())
    return h.hexdigest()


def mapping_digest(game, physical, train):
    """Commit the exact reconstructed maps, never materialize all policy lanes."""
    h = sha256()
    orbit = getattr(train, "sharing", None)
    h.update(_json(dict(widths=game.widths, physicalNodes=physical.nodes,
                        physicalUnits=physical.units, trunkNodes=physical.ntrunk,
                        representativeCards=orbit.cards if orbit else game.cards,
                        turnIndices=orbit.indices if orbit else list(range(49)),
                        suits=orbit.suits if orbit else [list(range(4))]*49)))
    def add(value, dtype):
        raw = np.asarray(value, dtype=dtype)
        check(raw.flags.c_contiguous, "noncontiguous mapping")
        h.update(raw.nbytes.to_bytes(8, "little"))
        h.update(memoryview(raw).cast("B"))
    def add_rows(rows, count, width, dtype):
        h.update((count*width*np.dtype(dtype).itemsize).to_bytes(8,"little"))
        seq=iter(rows)
        for start in range(0,count,4096):
            part=np.asarray(list(islice(seq,4096)),dtype=dtype)
            check(part.shape==(min(4096,count-start),width),"invalid mapping rows")
            h.update(memoryview(part).cast("B"))
        check(next(seq,None) is None,"mapping row count mismatch")
    add_rows(physical.dec,len(physical.dec),5,"<i8")
    # Tree keys are inserted in monotonically increasing global node order.
    # Validate this before hashing instead of allocating a full sorted copy.
    def ordered_keys():
        previous=-1
        for key,slot in physical.keys.items():
            check(key>previous,"unordered physical keys")
            previous=key
            yield key,slot
    add_rows(ordered_keys(),len(physical.keys),2,"<u4")
    for size, split, offsets, inverse in train.infos:
        add((size, split), "<u8")
        for x in offsets:
            add(x, "<u4")
        for x in inverse:
            add(x, "<u2")
    if orbit:
        for sides in orbit.inverse:
            for x in sides:
                add(x, "<u2")
    return h.hexdigest()


def _description(physical, train):
    check(bool(getattr(train, "e6m9", False)), "requires native E6M9 average")
    check(len(physical.infos) == 49, "expected physical layout")
    return layout.description(physical, train, hasattr(train, "iso"), True)


def _rebuild(game, info):
    physical = Tree(game)
    train = layout.prepare(game, physical, info["turnMapping"] == "exact-suits/1", True,
                           "frontierBatches" in info, "showdown" in info,
                           info.get("propagation") == "parent-fused/1", "riverMapping" in info,
                           "riverHandMapping" in info)
    check(_description(physical, train) == info, "native layout description mismatch")
    return physical, train


def _bank_specs(train):
    return [(train.units[0], "fp32", train.units[0]*4)] + [
        (n, "e6m9-words", e6m9.words(n)*4) for n, *_ in train.infos]


def requirements(physical, train, chunk_bytes=CHUNK_BYTES):
    """Exact raw bytes/D2H, disk upper estimate, incremental host buffer bound.

    Existing game/map/device allocations are outside this incremental estimate.
    No compression is implied. Disk bound includes the fixed manifest limit.
    """
    check(type(chunk_bytes) is int and 4<=chunk_bytes<=CHUNK_BYTES and not chunk_bytes%4,"invalid chunk size")
    specs = _bank_specs(train)
    chunks=sum((x[2]+chunk_bytes-1)//chunk_bytes for x in specs)
    check(chunks<=MAX_CHUNKS,"native chunk index capacity")
    avg = sum(x[2] for x in specs)
    check(2*avg == train.state, "native state/average mismatch")
    return dict(nativeAverageBytes=avg, physicalAverageBytes=physical.state//2,
                rawReadbackBytes=avg, representativeBanks=len(specs)-1,
                largestPullBytes=max(x[2] for x in specs),
                chunkCount=chunks,
                reopenEstimateBytes=128*(1<<20)+1024*(len(physical.trunk)+len(physical.group))+
                    physical.map_bytes+train.map_bytes+3*MANIFEST_LIMIT+MAX_CACHE_BYTES+4*CHUNK_BYTES,
                incrementalHostBytes=max(x[2] for x in specs)+4*CHUNK_BYTES+len(e6m9._table())*4+chunks*512+3*MANIFEST_LIMIT,
                diskUpperBytes=avg+len(MAGIC)+MANIFEST_LIMIT+FOOTER)


def _validate(data, encoding, cells, rounds):
    unit = 4 if encoding == "fp32" else 2
    check(len(data) % unit == 0 and 0 <= cells <= len(data)//unit, "wrong native bank chunk shape")
    if not cells:
        return
    if encoding == "fp32":
        values = np.frombuffer(data, "<f4", count=cells)
    else:
        codes = np.frombuffer(data, "<u2", count=cells)
        values = np.frombuffer(e6m9._table(), "<f4")[codes]
    maximum = rounds*(rounds+1)/2
    check(np.isfinite(values).all() and np.all(values >= 0) and np.all(values <= maximum),
          "invalid native average")


def checkpoint_quality(value):
    if value is None:return None
    exact(value,("basis","halfPct","targetHalfPct","targetMet","stopReason"))
    score,target=value["halfPct"],value["targetHalfPct"]
    check(value["basis"]=="gpu-checkpoint" and (score is None or (type(score) in (int,float) and isfinite(score) and score>=0)) and
          (target is None or (type(target) in (int,float) and isfinite(target) and 0<target<=100)),"invalid checkpoint quality")
    met=None if target is None else score is not None and score<=target
    check(value["targetMet"] is met and value["stopReason"]==("gpu-checkpoint-target" if met else "iteration-limit"),
          "inconsistent checkpoint quality")
    return value

def write(path, frame, game, physical, train, pull, *, rounds, build_sha256, poll=lambda: None,
          max_bytes=None, chunk_bytes=CHUNK_BYTES, expected_mapping_sha256=None, checkpoint=None, progress=None):
    """Freeze one immutable representative bank at a time, with ordered chunks.

    The pull callback is invoked exactly once per bank (including FP32 flop),
    always on this owner thread. No CUDA handle, policy expansion, regret, EV or
    hidden caller path is persisted. The caller must hold device/policy ownership.
    """
    check(sys.byteorder == "little", "little-endian research format required")
    check(type(frame) is bytes and len(frame) <= 512*1024, "invalid frozen input")
    check(loads(frame.decode("utf-8")) == game.spec, "wrong frozen input")
    check(type(rounds) is int and 1 <= rounds <= round_limit(0, True), "invalid rounds")
    check(_hex(build_sha256), "invalid producer build")
    check(type(chunk_bytes) is int and 4 <= chunk_bytes <= CHUNK_BYTES and not chunk_bytes % 4,
          "invalid chunk size")
    path = Path(path)
    check(not os.path.lexists(path), "destination exists")
    plan = requirements(physical, train, chunk_bytes)
    if max_bytes is not None:
        check(type(max_bytes) is int and max_bytes >= plan["nativeAverageBytes"]+len(MAGIC)+FOOTER,
              "native archive capacity")
    info = _description(physical, train)
    actual_mapping=mapping_digest(game,physical,train)
    if expected_mapping_sha256 is not None:
        check(_hex(expected_mapping_sha256) and actual_mapping==expected_mapping_sha256,"native mapping changed after preflight")
    else:
        # Research callers without a preflight witness get a fresh reconstruction.
        # Shipping callers must pin the witness before training to avoid retaining
        # a second geometry while the device is still resident.
        check(mapping_digest(game,*_rebuild(game,info))==actual_mapping,"native mapping is not reconstructible")
    manifest = dict(format=FORMAT, producer=PRODUCER, algorithm=e6m9.ALGORITHM,
        input=frame.decode("utf-8"), inputSha256=sha256(frame).hexdigest(), buildSha256=build_sha256,
        rounds=rounds, sourceQuality=checkpoint_quality(checkpoint), mapping=MAPPING, mappingImplementationSha256=mapping_implementation(),
        mappingSha256=actual_mapping, trainingLayout=info,
        publicNodes=physical.nodes, handCounts=list(game.widths), chunkBytes=chunk_bytes,
        nativeAverageBytes=plan["nativeAverageBytes"], physicalAverageBytes=plan["physicalAverageBytes"], banks=[])
    specs=_bank_specs(train)
    for cells,encoding,size in specs:
        manifest["banks"].append(dict(cells=cells,encoding=encoding,chunks=[
            dict(bytes=min(chunk_bytes,size-at),sha256="0"*64) for at in range(0,size,chunk_bytes)]))
    manifest_size=len(_json(manifest))
    check(manifest_size<=MANIFEST_LIMIT,"native manifest exceeds limit")
    planned_file_bytes=len(MAGIC)+plan["nativeAverageBytes"]+manifest_size+FOOTER
    if max_bytes is not None:
        check(planned_file_bytes<=max_bytes,"native archive capacity")
    check(shutil.disk_usage(path.parent).free>=planned_file_bytes,"insufficient staging disk")
    actual = 0
    def checked_write(fp, data):
        if max_bytes is not None:
            check(fp.tell()+len(data) <= max_bytes, "native archive capacity")
        check(fp.write(data) == len(data), "short native policy write")
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix=".native-policy-",suffix=".partial",delete=False) as fp:
            temp = Path(fp.name)
            checked_write(fp,MAGIC)
            for k, (cells, encoding, size) in enumerate(specs):
                poll()
                raw = memoryview(pull(k,size//4)).cast("B")
                check(raw.c_contiguous and raw.nbytes == size, "wrong device pull length")
                actual += size
                chunks = manifest["banks"][k]["chunks"]
                unit = 4 if encoding == "fp32" else 2
                for j,at in enumerate(range(0,size,chunk_bytes)):
                    poll()
                    data = raw[at:at+chunk_bytes]
                    _validate(data,encoding,min(len(data)//unit,max(0,cells-at//unit)),rounds)
                    checked_write(fp,data)
                    check(len(data)==chunks[j]["bytes"],"native chunk length changed")
                    chunks[j]["sha256"]=sha256(data).hexdigest()
                    del data
                del raw
                if progress is not None:progress(k+1,len(specs))
            check(actual == plan["rawReadbackBytes"], "wrong readback count")
            body = _json(manifest)
            check(len(body)==manifest_size,"native manifest size changed")
            pin = sha256(body).digest()
            checked_write(fp,body)
            checked_write(fp,pin+len(body).to_bytes(8,"little")+MAGIC)
            fp.flush()
            os.fsync(fp.fileno())
            size = fp.tell()
            check(size==planned_file_bytes,"native archive size changed")
        poll()
        # Same-volume, exclusive publication. Existing destinations are never replaced.
        if os.name == "nt":
            os.rename(temp,path)
        else:
            os.link(temp,path)
        return dict(manifestSha256=pin.hex(),archiveBytes=size,plannedArchiveBytes=planned_file_bytes,policyReadbackBytes=actual,
                    representativePulls=len(manifest["banks"])-1,flopPulls=1,
                    nativeAverageBytes=plan["nativeAverageBytes"],mappingSha256=manifest["mappingSha256"])
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class NativePolicy:
    """Bounded lazy strategy reader. `query` uses the same physical path contract.

    This class returns fixed strategy and reach only. It never claims EV/EQ/BR,
    training continuation or a legacy Full/Compact/Standard artifact.
    """
    def __init__(self,path,expected):
        check(sys.byteorder == "little" and _hex(expected), "missing native manifest pin")
        self.fp = reader.open_session_archive(Path(path))
        self.identity = reader.file_identity(self.fp)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.chunksRead = 0
        self.bytesRead = 0
        try:
            self._open(expected)
        except BaseException:
            self.close()
            raise

    def _open(self,expected):
        fp = self.fp
        end = fp.seek(0,2)
        check(end >= len(MAGIC)+FOOTER, "missing native footer")
        fp.seek(0)
        check(fp.read(len(MAGIC)) == MAGIC, "invalid native header")
        fp.seek(-FOOTER,2)
        pin, size = fp.read(32),int.from_bytes(fp.read(8),"little")
        check(fp.read(8)==MAGIC and 0 < size <= min(MANIFEST_LIMIT,end-FOOTER-len(MAGIC)),"invalid native footer")
        manifest_at = end-FOOTER-size
        fp.seek(manifest_at)
        raw = fp.read(size)
        check(sha256(raw).digest() == pin and pin.hex()==expected,"unexpected native manifest")
        m = loads(raw.decode("utf-8"))
        exact(m,("format","producer","algorithm","input","inputSha256","buildSha256","rounds","mapping",
                 "mappingImplementationSha256","mappingSha256","trainingLayout","publicNodes","handCounts","sourceQuality",
                 "chunkBytes","nativeAverageBytes","physicalAverageBytes","banks"))
        check(m["format"]==FORMAT and m["producer"]==PRODUCER and m["algorithm"]==e6m9.ALGORITHM and
              m["mapping"]==MAPPING and m["mappingImplementationSha256"]==mapping_implementation(),"unsupported native mapping implementation")
        check(_hex(m["inputSha256"]) and _hex(m["buildSha256"]) and _hex(m["mappingSha256"]) and
              isinstance(m["input"],str) and len(m["input"].encode())<=512*1024 and
              sha256(m["input"].encode()).hexdigest()==m["inputSha256"],"invalid native source identity")
        check(type(m["rounds"]) is int and 1<=m["rounds"]<=round_limit(0,True),"invalid native rounds")
        checkpoint_quality(m["sourceQuality"])
        chunk_bytes=m["chunkBytes"]
        check(type(chunk_bytes) is int and 4<=chunk_bytes<=CHUNK_BYTES and not chunk_bytes%4,"invalid native chunk size")
        game=Game(loads(m["input"]))
        physical,train=_rebuild(game,m["trainingLayout"])
        plan=requirements(physical,train,chunk_bytes)
        check(mapping_digest(game,physical,train)==m["mappingSha256"] and physical.nodes==m["publicNodes"] and
              list(game.widths)==m["handCounts"] and plan["nativeAverageBytes"]==m["nativeAverageBytes"] and
              plan["physicalAverageBytes"]==m["physicalAverageBytes"],"native geometry/mapping mismatch")
        specs=_bank_specs(train)
        check(type(m["banks"]) is list and len(m["banks"])==len(specs),"missing native banks")
        offsets=[]; at=len(MAGIC)
        for b,(cells,encoding,bank_bytes) in zip(m["banks"],specs,strict=True):
            exact(b,("cells","encoding","chunks"))
            check(type(b["cells"]) is int and b["cells"]==cells and b["encoding"]==encoding and
                  type(b["chunks"]) is list,"invalid native bank")
            lengths=list(range(0,bank_bytes,chunk_bytes))
            check(len(b["chunks"])==len(lengths),"native chunk coverage")
            bank_offsets=[]
            for entry,start in zip(b["chunks"],lengths,strict=True):
                exact(entry,("bytes","sha256"))
                count=min(chunk_bytes,bank_bytes-start)
                check(type(entry["bytes"]) is int and entry["bytes"]==count and _hex(entry["sha256"]),"invalid native chunk")
                bank_offsets.append(at);at+=count
            offsets.append(bank_offsets)
        check(at==manifest_at,"native payload coverage mismatch")
        self.meta,self.game,self.physical,self.train=m,game,physical,train
        self.offsets=offsets
        # Source ordinal precedes each physical decision's same-seat slot within
        # its board. The mapping follows export_fast.Decoder.mapping without
        # allocating a dense physical bank or all scatter permutations.
        self.slots=[[[] for _ in range(49)] for _ in range(2)]
        self.slot_pos=[{},{}]
        for s,slot,card,arity,_ in physical.dec:
            self.slot_pos[s][slot]=(card,len(self.slots[s][card]))
            self.slots[s][card].append((slot,arity))
        self._check_identity()

    def _check_identity(self):
        check(reader.file_identity(self.fp)==self.identity,"native source changed")

    def _chunk(self,bank,j):
        self._check_identity()
        key=(bank,j)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        b=self.meta["banks"][bank];entry=b["chunks"][j]
        self.fp.seek(self.offsets[bank][j]);data=self.fp.read(entry["bytes"])
        check(len(data)==entry["bytes"] and sha256(data).hexdigest()==entry["sha256"],"native chunk checksum mismatch")
        unit=4 if b["encoding"]=="fp32" else 2
        consumed=j*self.meta["chunkBytes"]//unit
        _validate(data,b["encoding"],min(len(data)//unit,max(0,b["cells"]-consumed)),self.meta["rounds"])
        self._check_identity()
        self.chunksRead+=1;self.bytesRead+=len(data)
        while self.cache and self.cache_bytes+len(data)>MAX_CACHE_BYTES:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=len(old)
        self.cache[key]=data;self.cache_bytes+=len(data)
        return data

    def _read(self,bank,at,count):
        b=self.meta["banks"][bank];unit=4 if b["encoding"]=="fp32" else 2
        check(0<=at and 0<=count and at+count<=b["cells"],"native row exceeds bank")
        begin,end=at*unit,(at+count)*unit
        chunk=self.meta["chunkBytes"]
        data=bytearray()
        while begin<end:
            j,pos=divmod(begin,chunk);part=self._chunk(bank,j)
            take=min(end-begin,len(part)-pos)
            check(take>0,"native row coverage")
            data.extend(memoryview(part)[pos:pos+take]);begin+=take
        if unit==4:
            return np.frombuffer(data,"<f4")
        return np.frombuffer(e6m9._table(),"<f4")[np.frombuffer(data,"<u2")]

    def raw_decision(self,group,i,n):
        """Exact decoded FP32 rows in physical hand order, with dead rows None."""
        check(n.kind=="d", "expected decision")
        seat=n.seat;width=self.game.widths[seat];arity=len(n.edges)
        if not group:
            bank=0;offset=n.offset;pitch=width;inverse=range(width)
        else:
            index=group-1;orbit=getattr(self.train,"sharing",None)
            k=orbit.indices[index] if orbit else index
            card,pos=self.slot_pos[seat][self.physical.keys[i]]
            check(card==n.card+1,"native decision card mismatch")
            source_card=card
            if orbit and card:
                physical_rivers=[r for r in self.game.cards if r!=self.game.cards[index]]
                source_rivers=[r for r in self.game.cards if r!=orbit.cards[k]]
                source_card=1+source_rivers.index(layout._card(physical_rivers[card-1],orbit.suits[index]))
            source_slot,source_arity=self.slots[seat][source_card][pos]
            check(source_arity==arity,"native action ordering mismatch")
            _,_,maps,mapped=self.train.infos[k]
            offset,packed=maps[seat][2*source_slot:2*source_slot+2]
            ordinal,pitch=divmod(packed,65536)
            check(ordinal==source_card,"native map ordinal mismatch")
            perm=orbit.inverse[index][seat] if orbit else range(width)
            inverse=[mapped[seat][ordinal*width+h] for h in perm]
            # Independently compare each physical blocker and representative lane.
            _,_,physical_maps,physical_inv=self.physical.infos[index]
            physical_slot=self.physical.keys[i]
            actual_ordinal=physical_maps[seat][2*physical_slot+1]>>16
            live=physical_inv[seat][actual_ordinal*width:(actual_ordinal+1)*width]
            check(actual_ordinal==card and all((a==65535)==(b==65535) for a,b in zip(inverse,live,strict=True)) and
                  set(x for x in inverse if x!=65535)==set(range(pitch)),"native blocker or representative mismatch")
            bank=k+1
        values=self._read(bank,offset,arity*pitch)
        return [None if j==65535 else [float(values[a*pitch+j]) for a in range(arity)] for j in inverse]

    def decision(self,group,i,n):
        """Dense action-major decoded row; blocked lanes are zero.
        This is the intended adapter boundary for policy-only Study consumers.
        """
        raw=self.raw_decision(group,i,n)
        out=np.zeros((len(n.edges),self.game.widths[n.seat]),"<f4")
        for hand,row in enumerate(raw):
            if row is not None:out[:,hand]=row
        return out.ravel()

    def strategy(self,group,i,n):
        rows=[]
        for row in self.raw_decision(group,i,n):
            if row is None:
                rows.append(None);continue
            total=fsum(row)
            rows.append([x/total if total else 1/len(row) for x in row])
        return rows

    def query(self,path,start=0):
        self._check_identity()
        result=reader.query(self.fp,self.game,self.physical,path,start,strategy_provider=self.strategy)
        self._check_identity()
        return result

    def verify_all(self,poll=lambda:None):
        for k,bank in enumerate(self.meta["banks"]):
            for j in range(len(bank["chunks"])):
                poll();self._chunk(k,j)
        self._check_identity()
        return True

    def close(self):
        self.cache.clear();self.cache_bytes=0;self.fp.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
