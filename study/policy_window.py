"""Explicit complete river window: topology + exact normalized FP64 policy only.

This is an additive research layout, distinct from physical-average FP32 and
legacy valued S1. No values, payoff matrices or training state are serialized.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from os import fstat
from collections import OrderedDict
import numpy as np
from . import codec, reports as report_api
from .capacity import Budget, MIB, directory, publish
from .cards import showdown
from .model import Game,Node,at
from .store import _check

LAYOUT="policy-explicit-river-window/1"
ENCODING="normalized-policy-fp64/1"
PROFILE="fixed-policy-lazy/1"
SOURCE="locked-river-window/1"
CODEC="row-major-fp64-zstd/1"
MAX_NODES=20000
MAX_PAIR_CELLS=20_000_000
MAX_CACHE_BYTES=4*MIB
DECK={r+s for r in "23456789TJQKA" for s in "cdhs"}
HEX=re.compile("[0-9a-f]{64}\\Z")
UNITS=dict(amount="cbb",ev="display-bb",quality="centred-bb",frequency="fraction",equity="fraction")


def _digest(v):
    return isinstance(v,str) and HEX.fullmatch(v) is not None


def _cbb(v):
    _check(type(v) in (int,float) and isfinite(v) and v>=0 and abs(round(v*100)-v*100)<1e-7,"invalid window chip value")
    return round(v*100)


def _rows_valid(data,width,actions):
    _check(data.shape==(width,actions) and np.isfinite(data).all() and (data>=0).all() and
           np.allclose(data.sum(axis=1),1,rtol=0,atol=1e-10),"invalid normalized window policy")


def _walk(node,path=(),folder=None):
    yield path,node,folder
    for i,child in node.children.items():
        yield from _walk(child,path+(i,), node.actor if node.actions[i]=="fold" else None)


def save_window(output,game,policy,meta,*,budget=Budget(),cancel=None):
    """Atomically publish exact derived rows then verify all indexed chunks."""
    output=Path(output)
    entries=list(_walk(game.root))
    _check(len(entries)==meta["provenance"]["nodes"] and 0<len(entries)<=MAX_NODES and
           len(entries)*len(game.hands[0])*len(game.hands[1])<=MAX_PAIR_CELLS,"window capacity mismatch")
    logical=sha256(); blocks=[]; records=[]; used=set()
    estimate=4*MIB+len(entries)*2048+sum(8*np.asarray(a).size+1024 for a in policy.values())
    with publish(output,"compact",estimate,budget,cancel) as sink:
        for i,(path,node,folder) in enumerate(entries):
            sink.check()
            records.append(dict(path=list(path),paidCbb=list(map(_cbb,node.paid)),actor=node.actor,
                                actions=list(node.actions),terminal=None if node.actor is not None else
                                "fold" if folder is not None else "showdown",foldSeat=folder))
            if node.actor is None:
                continue
            a=np.ascontiguousarray(policy[path],dtype="<f8")
            _rows_valid(a,len(game.hands[node.actor]),len(node.actions))
            raw=a.tobytes();logical.update(raw);used.add(path)
            compressed=codec.pack(raw,level=1)
            sink.write_block(compressed)
            blocks.append([i,len(raw),len(compressed),sha256(compressed).hexdigest()])
        _check(used==set(policy),"policy contains an unrelated decision")
        meta=dict(meta,storageMode="compact",strategyEncoding=ENCODING,analysisProfile=PROFILE,
                  sourceKind=SOURCE,capabilities=["strategy","reach"],metricsState="not-materialized")
        meta["provenance"]=dict(meta["provenance"],policySha256=logical.hexdigest())
        manifest=sink.finish(dict(storageMode="compact",layout=LAYOUT,codec=CODEC,meta=meta,nodes=records,blocks=blocks))
        with PolicyWindow(sink.fp.name,manifest) as db:
            _check(db.verify() and db.summary([])["ev"]==[None,None],"window root or policy readback failed")
        size=sink.tell()
    return dict(manifestSha256=manifest,archiveBytes=size,gameId=meta["gameId"],nodes=len(entries),
                layout=LAYOUT,analysisProfile=PROFILE,strategyEncoding=ENCODING,
                logicalPolicySha256=logical.hexdigest(),archiveByteVerified=True,metricsState="not-materialized")


class PolicyWindow:
    """Bounded explicit topology, on-demand strategy rows and local metrics."""
    def __init__(self,path,digest):
        _check(_digest(digest),"trusted window manifest digest required")
        self.fp=open(path,"rb",buffering=0);self.digest=digest
        self.path=Path(path)
        self.cache=OrderedDict();self.used=0
        try:
            self.stamp=self._stamp()
            obj,end,_=directory(self.fp,digest);self.meta=obj["meta"]
            m=self.meta;g=m["game"];p=m["provenance"]
            _check(obj["layout"]==LAYOUT and obj["codec"]==CODEC and obj["storageMode"]=="compact" and
                   m["storageMode"]=="compact" and m["analysisProfile"]==PROFILE and m["strategyEncoding"]==ENCODING and
                   m["sourceKind"]==SOURCE and m["metricsState"]=="not-materialized" and m["capabilities"]==["strategy","reach"] and
                   m["scope"]=="complete-subtree" and m["mode"] in ("response","equilibrium") and
                   m["currency"]=="bb" and m["units"]==UNITS and _digest(p["policySha256"]) and
                   _digest(m["gameId"]) and _digest(m["contextId"]),"invalid policy window profile")
            _check(all(_digest(p[k]) for k in ("referenceStudyId","referenceGameId","referenceContextId",
                                              "referencePolicySha256","referenceReportSha256")) and
                   p["referencePolicy"]=="exact" and type(p["streetBaseCbb"]) is int,
                   "invalid exact policy window reference")
            board=tuple(g["board"]);_check(len(board)==len(set(board))==5 and all(c in DECK for c in board),"invalid river board")
            hands=tuple(tuple(s) for s in g["hands"]);weights=tuple(np.asarray(s,dtype=float) for s in g["weights"])
            _check(len(hands)==len(weights)==2 and all(0<len(s)<=1326 for s in hands),"invalid river ranges")
            for side,w in zip(hands,weights,strict=True):
                _check(w.shape==(len(side),) and np.isfinite(w).all() and (w>=0).all() and
                       len({frozenset((h[:2],h[2:])) for h in side})==len(side) and
                       all(len(h)==4 and h[:2] in DECK and h[2:] in DECK and h[:2]!=h[2:] and
                           (v==0 or (h[:2] not in board and h[2:] not in board)) for h,v in zip(side,w,strict=True)),
                       "invalid physical river hand or reach")
            records=obj["nodes"];_check(type(records) is list and len(records)==p["nodes"] and
                0<len(records)<=MAX_NODES and len(records)*len(hands[0])*len(hands[1])<=MAX_PAIR_CELLS,"invalid explicit window node count")
            self.nodes={};self.terminal={};self.paths=[]
            for rec in records:
                path=tuple(rec["path"]);_check(len(path)<=96 and all(type(i) is int and i>=0 for i in path) and path not in self.nodes,"invalid explicit node path")
                paid=rec["paidCbb"];actor=rec["actor"];actions=rec["actions"];terminal=rec["terminal"];fold=rec["foldSeat"]
                _check(type(paid) is list and len(paid)==2 and all(type(x) is int and x>=0 for x in paid),"invalid explicit paid state")
                _check(type(actions) is list and len(actions)==len(set(actions))<=10,"invalid explicit action menu")
                if actor is None:
                    _check(not actions and terminal in ("fold","showdown") and paid[0]==paid[1] and
                           ((type(fold) is int and fold in (0,1)) if terminal=="fold" else fold is None),"invalid explicit terminal")
                    self.terminal[path]=(terminal,fold)
                else:
                    _check(type(actor) is int and actor in (0,1) and len(actions)>0 and terminal is None and fold is None and
                           paid[actor]<=paid[1-actor],"invalid explicit decision")
                self.nodes[path]=Node(board,tuple(x/100 for x in paid),actor,tuple(actions));self.paths.append(path)
            _check(() in self.nodes and self.paths[0]==() and self.nodes[()].actor is not None and
                   list(self.nodes[()].paid)==g["paidBb"] and _cbb(g["potBb"])>0,"invalid window root")
            for path,n in self.nodes.items():
                if path:
                    _check(path[:-1] in self.nodes,"orphan window node")
                    parent=self.nodes[path[:-1]]
                    _check(parent.actor is not None and path[-1]<len(parent.actions),"illegal explicit edge")
                    parent.children[path[-1]]=n
            for path,n in self.nodes.items():
                if n.actor is None:
                    _check(not n.children,"terminal child")
                    continue
                _check(set(n.children)==set(range(len(n.actions))),"incomplete explicit action domain")
                paid=list(map(_cbb,n.paid)); actor=n.actor; facing=paid[actor]<paid[1-actor]
                _check(("fold" in n.actions and "call" in n.actions and "check" not in n.actions) if facing
                       else n.actions[0]=="check" and "call" not in n.actions and "fold" not in n.actions,
                       "invalid facing menu")
                for i,label in enumerate(n.actions):
                    child=n.children[i];want=paid.copy();childpath=path+(i,)
                    if label=="fold":
                        want=[min(paid)]*2
                        _check(self.terminal.get(childpath)==("fold",actor),"wrong fold terminal")
                    elif label=="call":
                        want=[max(paid)]*2
                        _check(self.terminal.get(childpath)==("showdown",None),"wrong call terminal")
                    elif label=="check":
                        if actor==1:
                            _check(self.terminal.get(childpath)==("showdown",None),"river must end after second check")
                    else:
                        v=re.fullmatch(("raise-to:" if facing else "bet-to:")+r"([1-9][0-9]{0,9})",label)
                        _check(v is not None,"invalid explicit bet label")
                        want[actor]=p["streetBaseCbb"]+int(v.group(1))
                        _check(want[actor]>max(paid) and child.actor==1-actor,"invalid explicit bet transition")
                    _check(list(map(_cbb,child.paid))==want and (child.actor is None or child.actor==1-actor),"wrong explicit commitment or actor")
            # Rebuild in deterministic preorder for body hash identity.
            _check(self.paths==[path for path,_,_ in _walk(self.nodes[()])],"noncanonical explicit node order")
            self.game=Game(self.nodes[()],g["potBb"],hands,weights,p)
            _check(self.game.identity()==m["gameId"],"window game identity mismatch")
            self.index={};atbyte=8
            expected=[i for i,key in enumerate(self.paths) if self.nodes[key].actor is not None]
            _check(type(obj["blocks"]) is list and len(obj["blocks"])==len(expected),"incomplete policy blocks")
            for entry,i in zip(obj["blocks"],expected,strict=True):
                n=self.nodes[self.paths[i]];raw=8*len(hands[n.actor])*len(n.actions)
                _check(len(entry)==4 and entry[0]==i and type(entry[1]) is int and entry[1]==raw and
                       type(entry[2]) is int and 0<entry[2]<=raw+raw//255+1024 and _digest(entry[3]),"invalid explicit block index")
                self.index[self.paths[i]]=(atbyte,entry[2],raw,entry[3]);atbyte+=entry[2]
            _check(atbyte==end,"explicit archive body coverage mismatch")
            self.live=[np.asarray([h[:2] not in board and h[2:] not in board for h in s]) for s in hands]
            cards=[[{h[:2],h[2:]} for h in s] for s in hands]
            self.legal=np.asarray([[a.isdisjoint(b) for b in cards[1]] for a in cards[0]]) & self.live[0][:,None] & self.live[1]
            self.initial=self._joint(weights)[2];_check(self.initial>0,"unreachable window root")
            self._validate_constraint()
            self._unchanged()
        except BaseException:
            self.close();raise

    def _validate_constraint(self):
        p=self.meta["provenance"];q=self.meta["constraint"];cert=self.meta["nodeLock"]
        digest=sha256(json.dumps(q,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        root,absolute=p["referenceRoot"],p["referencePath"]
        _check(type(root) is list and type(absolute) is list and absolute[:len(root)]==root and
               all(type(x) in (str,int) for x in root+absolute) and
               q["path"]==absolute[len(root):] and digest==p["constraintSha256"] and
               q["reportSha256"]==p["referenceReportSha256"],"window constraint provenance mismatch")
        path=self._key(q["path"]);n=self.nodes[path]
        _check(n.actor is not None and type(q["actor"]) is int and q["actor"]==n.actor and q["board"]==list(n.board) and
               q["actions"]==list(n.actions) and q["kind"] in ("manual","plan","aggregate") and
               cert["mode"]==self.meta["mode"],"window constraint identity mismatch")
        for kind in ("restricted","unlocked"):
            for v in cert[kind].values():
                _check(type(v) in (int,float) and isfinite(v) and v>=0,"invalid lock quality certificate")
        if q["kind"] in ("manual","plan"):
            _check(type(q["rows"]) is dict and q["rows"] and all(h in self.game.hands[n.actor] for h in q["rows"]),
                   "invalid bound lock rows")
        if "target" in q:
            mass=np.asarray(self.meta["constraintEvidence"]["referenceJointMass"],dtype=float)
            _check(mass.shape==(len(self.game.hands[n.actor]),) and np.isfinite(mass).all() and
                   (mass>=0).all() and mass.sum()>0 and q["action"] in n.actions and
                   0<=q["target"]<=1,"invalid aggregate reference weight evidence")
        elif "constraintEvidence" in self.meta:
            raise ValueError("unexpected aggregate evidence")

    def _verify_constraint_rows(self):
        q=self.meta["constraint"];path=tuple(q["path"]);n=self.nodes[path];mix=self._read(path)
        if "rows" in q:
            for hand,actions in q["rows"].items():
                i=self.game.hands[n.actor].index(hand)
                for label,v in actions.items():
                    _check(label in n.actions and type(v) in (int,float) and 0<=v<=1 and
                           abs(mix[i,n.actions.index(label)]-v)<=1e-10,"derived constraint row mismatch")
        if "target" in q:
            mass=np.asarray(self.meta["constraintEvidence"]["referenceJointMass"],dtype=float)
            j=n.actions.index(q["action"]);actual=float(mass@mix[:,j]/mass.sum())
            target=[x for x in self.meta["nodeLock"]["targets"] if x["path"]==q["path"] and x["action"]==q["action"]]
            _check(len(target)==1 and abs(actual-q["target"])<=1e-9 and abs(actual-target[0]["onReference"])<=1e-9,
                   "derived aggregate reference frequency mismatch")
            current=self._strategy(path)["frequencies"]
            achieved=target[0]["achieved"]
            _check((current is None and achieved is None) or
                   (current is not None and achieved is not None and abs(current[j]-achieved)<=1e-9),
                   "derived achieved aggregate frequency mismatch")

    def _stamp(self):
        a=fstat(self.fp.fileno());b=self.path.stat()
        x=(a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)
        _check(x[:4]==(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns),"window archive replaced")
        return x

    def _unchanged(self):
        _check(self._stamp()==self.stamp,"window archive changed")

    def close(self):self.cache.clear();self.fp.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _read(self,path,retain=True):
        self._unchanged()
        if path in self.cache:
            self.cache.move_to_end(path);return self.cache[path]
        off,size,raw,digest=self.index[path];self.fp.seek(off);packed=self.fp.read(size)
        _check(len(packed)==size and sha256(packed).hexdigest()==digest,"corrupt window policy block")
        data=codec.unpack(packed,raw)
        _check(len(data)==raw,"incorrect window policy block length")
        n=self.nodes[path];a=np.frombuffer(data,"<f8").reshape(len(self.game.hands[n.actor]),len(n.actions))
        _rows_valid(a,len(self.game.hands[n.actor]),len(n.actions))
        if retain and a.nbytes<=MAX_CACHE_BYTES:
            while self.cache and self.used+a.nbytes>MAX_CACHE_BYTES:
                _,old=self.cache.popitem(last=False);self.used-=old.nbytes
            self.cache[path]=a;self.used+=a.nbytes
        self._unchanged()
        return a

    def verify(self):
        h=sha256()
        for path in self.index:h.update(self._read(path,False).tobytes())
        self._verify_constraint_rows()
        self._unchanged()
        return h.hexdigest()==self.meta["provenance"]["policySha256"]

    def _key(self,path):
        _check(type(path) in (list,tuple) and all(type(x) is int for x in path) and tuple(path) in self.nodes,"invalid river window path")
        return tuple(path)

    def _reach(self,path):
        w=[x.copy() for x in self.game.weights]
        for i,step in enumerate(path):
            n=self.nodes[path[:i]];w[n.actor]*=self._read(path[:i])[:,step]
        return w

    def _joint(self,w):
        reach=[x*ok for x,ok in zip(w,self.live)]
        opp=[np.einsum("ij,j->i",self.legal,reach[1]),np.einsum("ij,i->j",self.legal,reach[0])]
        joint=[a*b for a,b in zip(reach,opp)]
        return opp,joint,float(joint[0].sum())

    def _strategy(self,path):
        self._unchanged()
        path=self._key(path);n=self.nodes[path];w=self._reach(path);opp,joint,mass=self._joint(w)
        mix=self._read(path) if n.actor is not None else None
        freq=(joint[n.actor]@mix/mass).tolist() if mix is not None and mass else None
        summary=dict(gameId=self.meta["gameId"],path=list(path),board=list(n.board),kind=n.kind,actor=n.actor,
                    actions=list(n.actions),potBb=self.game.pot+sum(n.paid),
                    absoluteReach=mass/self.initial,frequencies=freq,ev=[None,None],eq=[None,None],valueStatus="deferred")
        rows=[]
        for s in (0,1):
            rows.append([dict(combo=h,reach=float(w[s][i]),opponentMass=float(opp[s][i]),jointMass=float(joint[s][i]),
                               strategy=mix[i].tolist() if s==n.actor and self.live[s][i] else None,
                               ev=None,eq=None,actionEv=None) for i,h in enumerate(self.game.hands[s])])
        self._unchanged()
        return dict(summary,rows=rows)

    def summary(self,path):
        return {k:v for k,v in self._strategy(path).items() if k!="rows"}

    def page(self,path,seat,start=0):
        _check(type(seat) is int and seat in (0,1) and type(start) is int and start>=0,"invalid window page")
        result=self._strategy(path);rows=result.pop("rows")[seat]
        return dict(result,seat=seat,start=start,total=len(rows),rows=rows[start:start+100])

    def metric_report(self, path, *, limit=None):
        """Project the selected subtree in whole OOP row bands, at FP64 precision.

        Only matrices on the current DFS stack are live. Children omit all past
        reach. Each selected action is projected *before* multiplying by its
        parent's frequency, preserving zero-frequency action EVs.
        """
        from .policy_views import _workspace, ResourceBudgetExceeded
        key = self._key(path)
        root = self.nodes[key]
        budget = _workspace(limit)
        left, right = self.game.hands
        rows = len(left)+len(right)
        layers = {}
        for p in self.paths:
            if p[:len(key)] == key:
                layers[len(p)] = max(layers.get(len(p), 0), self.index[p][2] if p in self.index else 0)
        # One policy block per live ancestor, decompression, projected root rows,
        # cached policies, and per-band rank, eligibility, DFS and product scratch.
        fixed = (16*MIB + rows*1024 + 3*sum(layers.values()) + 8*layers[len(key)])
        per_row = (len(layers)+8)*len(right)*8
        minimum = fixed + per_row
        message = "explicit river fixed-policy resource budget exceeded"
        budget.admit(minimum, message, stage="river")
        reach = self._reach(key)
        opp, joint, mass = self._joint(reach)
        actor = root.actor
        fold = self.terminal.get(key, (None, None))[0] == "fold"
        ev = [np.zeros(len(side)) for side in self.game.hands]
        equity = [np.zeros_like(x) for x in ev]
        action = None if actor is None else np.zeros((len(ev[actor]), len(root.actions)))

        def band(start, stop):
            section = slice(start, stop)
            eligible = self.legal[section]
            rank = None if fold else showdown(root.board, (left[section], right))
            if not fold:
                np.multiply(rank, eligible, out=rank)
            def add(m, target, seat):
                if seat == 0:
                    target[section] += np.einsum("ij,j->i", m, reach[1])
                else:
                    target -= np.einsum("ij,i->j", m, reach[0][section])

            # Explicit recursion argument keeps a completed band out of a
            # reference cycle, even when many one-row bands are necessary.
            def visit(walk, p):
                node = self.nodes[p]
                if p in self.terminal:
                    kind, loser = self.terminal[p]
                    half = (self.game.pot+sum(node.paid))/2
                    if kind == "fold":
                        return eligible*(-half if loser == 0 else half)
                    return rank*half
                mix = self._read(p)
                accum = np.zeros(eligible.shape)
                for j in range(len(node.actions)):
                    child = walk(walk, p+(j,))
                    if p == key:
                        add(child, action[:, j], actor)
                    child *= mix[section, j, None] if node.actor == 0 else mix[:, j]
                    accum += child
                    del child
                return accum

            values = visit(visit, key)
            for seat in (0, 1):
                add(values, ev[seat], seat)
                if not fold:
                    add(rank, equity[seat], seat)

        start = 0
        while start < len(left):
            count = len(left)-start
            try:
                budget.admit(fixed+count*per_row, message, stage="river")
            except ResourceBudgetExceeded as exc:
                count = (exc.detail["limit"]-fixed)//per_row
                if count < 1:
                    raise ResourceBudgetExceeded(message, exc.code, **dict(exc.detail, required=minimum)) from exc
            band(start, start+count)
            start += count
        result = self._strategy(key)
        for s in (0, 1):
            denom = opp[s]
            base = self.game.pot/2+root.paid[s]
            valid = denom > 0
            ev[s][valid] = ev[s][valid]/denom[valid]+base
            equity[s][valid] = (1.+equity[s][valid]/denom[valid])*.5
            if s == actor:
                action[valid] = action[valid]/denom[valid, None]+base
            for i, row in enumerate(result["rows"][s]):
                if joint[s][i] > 0:
                    row["ev"] = float(ev[s][i])
                    row["eq"] = None if fold else float(equity[s][i])
                    if s == actor:
                        row["actionEv"] = action[i].tolist()
            if mass:
                result["ev"][s] = float(joint[s] @ ev[s]/mass)
                if not fold:
                    result["eq"][s] = float(joint[s] @ equity[s]/mass)
        result["valueStatus"] = "ready"
        return result


class MetricPage:
    def __init__(self,db,path,*,limit=None):
        self.meta=db.meta;self.data=db.metric_report(path,limit=limit)
    def summary(self,path):
        _check(list(path)==self.data["path"],"metric position mismatch")
        return {k:v for k,v in self.data.items() if k!="rows"}
    def page(self,path,seat,start):
        rows=self.data["rows"][seat]
        return dict(self.summary(path),seat=seat,start=start,total=len(rows),rows=rows[start:start+100])
