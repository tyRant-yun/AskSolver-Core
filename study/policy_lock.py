"""Research candidate: exact physical policy archive -> bounded river NodeLock.

Reuse the existing CPU constrained solver and reference report contracts. Do
not materialize or persist legacy valued S1. GPU and other streets blocked.
"""
from hashlib import sha256
import json
from math import isclose,fsum
from pathlib import Path
import numpy as np

from . import locks,reports,policy_archive,policy_views
from .capacity import Budget
from .cards import showdown
from .evaluate import reports as evaluate
from .model import Game,Node,at
from .policy_window import (save_window,ENCODING,LAYOUT,PROFILE,UNITS,MAX_NODES,MAX_PAIR_CELLS)
from .solve import solve
from .store import _check

MIB=1<<20


def _hash(x):return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _close(a,b):
    if a is None or b is None:return a is b
    if isinstance(a,(tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(_close(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=2e-5,abs_tol=2e-6)


def _cost(n,widths,depth,rounds,memory):
    pairs=widths[0]*widths[1];cells=n*pairs;rows=n*sum(widths)
    estimate=2*MIB+cells*16+(depth+4)*pairs*64+rows*1024+n*4096
    _check(type(memory) is int and 0<memory<=2<<30 and estimate<=min(memory,1<<30) and
           n<=MAX_NODES and cells<=MAX_PAIR_CELLS and depth<=96 and cells*rounds<=4_000_000_000 and
           n*rounds<=1_000_000,"river lock window exceeds work or memory budget")
    return dict(nodes=n,pairCells=cells,estimatedBytes=estimate,
                estimatedArchiveBytes=4*MIB+n*2048+rows*512,rounds=rounds)


def reference_window(db,q,*,memory_bytes):
    """Reconstruct actual river decisions and both conditioned ranges from
    authenticated physical chunks. No training or old EV/EQ planes.
    """
    meta=db.meta;p=meta["provenance"];digest=db._blocks.digest
    _check(q["studyId"]==digest and meta["analysisProfile"]==PROFILE and
           meta["strategyEncoding"]=="raw-average-fp32" and meta["scope"]=="complete-tree" and
           meta["units"]==UNITS and "referencePolicy" not in q,"exact physical strategy reference required")
    _check(q["mode"] in ("response","equilibrium") and type(q["rounds"]) is int and 1<=q["rounds"]<=1000,
           "invalid constrained solve request")
    root,path=q["root"],q["path"]
    _check(type(root) is list and type(path) is list and len(path)<=96 and
           all(type(k) in (str,int) for k in root+path) and path[:len(root)]==root,"invalid lock window path")
    rootkey,targetkey=tuple(root),tuple(path)
    initial=db.policy_summary(root);target=db.policy_summary(path)
    _check(len(initial["board"])==len(target["board"])==5 and initial["board"]==target["board"] and
           initial["kind"]==target["kind"]=="decision" and initial["absoluteReach"]>0 and target["absoluteReach"]>0
           and len(target["actions"])>1,"only reachable decision nodes in one river window are supported")
    _check(q["mode"]!="response" or q["rule"]["kind"]!="aggregate","aggregate requires constrained equilibrium")
    source_stamp=policy_views.archive_stamp(db)
    memory_bytes=min(memory_bytes,policy_views._host_room())
    raw=db._game;start=db._position(rootkey);rootnode=db._node(start.index)
    widths=tuple(raw.widths);rounds=1 if q["mode"]=="response" else q["rounds"]
    offset=min(start.paid);street_base=(rootnode.amount-raw.pot)//2-offset
    pot=(raw.pot+2*offset)/100
    _check(pot>0,"invalid river matched pot")
    # Traverse only selected physical river subtree; bound before payoff allocation.
    todo=[(rootkey,0)]; count=depth=0
    while todo:
        key,d=todo.pop();count+=1;depth=max(depth,d)
        _cost(count,widths,depth,rounds,memory_bytes)
        pos=db._position(key);n=db._node(pos.index)
        _check(n.kind in ("d","s","f"),"river window unexpectedly contains chance")
        if n.kind=="d":todo.extend((key+(i,),d+1) for i in range(len(n.edges)))
    cost=_cost(count,widths,depth,rounds,memory_bytes)
    hands=tuple(tuple(s) for s in raw.hands);board=tuple(initial["board"])
    weights=tuple(np.asarray(w,dtype=float).copy() for w in start.reach)
    comparison=showdown(board,hands);policy={}
    def build(key,folder=None):
        pos=db._position(key);n=db._node(pos.index)
        _check(pos.board==board,"river window board changed")
        result=Node(board,tuple((v-offset)/100 for v in pos.paid))
        summary=db.policy_summary(key)
        _check(_close(pot+sum(result.paid),summary["potBb"]),"window pot mismatch")
        if n.kind=="f":
            _check(folder==n.seat,"window folder mismatch")
            result.payoff=np.full(widths,(-1 if folder==0 else 1)*n.amount/100)
        elif n.kind=="s":
            _check(folder is None,"showdown after fold")
            result.payoff=comparison*(n.amount/100)
        else:
            result.actor=n.seat;result.actions=tuple(summary["actions"])
            rows=db._strategy(pos.group,pos.index,pos.dead)
            pad=[1/len(n.edges)]*len(n.edges)
            policy[key[len(rootkey):]]=np.asarray([r if r is not None else pad for r in rows],dtype="<f8")
            result.children.update((i,build(key+(i,),n.seat if label=="fold" else None))
                                   for i,label in enumerate(result.actions))
        return result
    provenance=dict(referenceStudyId=digest,referenceGameId=meta["gameId"],referenceContextId=meta["contextId"],
                    referencePolicy="exact",referenceEncoding=meta["strategyEncoding"],referencePolicySha256=p["policySha256"],
                    referenceRoot=root,referencePath=path,inputSha256=p.get("inputSha256",meta["gameId"]),
                    prefix=p.get("prefix",[])+root,sourceBoard=p.get("sourceBoard",meta["game"]["board"]),
                    absoluteReach=p.get("absoluteReach",1)*initial["absoluteReach"],nodes=count,
                    streetBaseCbb=street_base)
    game=Game(build(rootkey),pot,hands,weights,provenance)
    _check(source_stamp==policy_views.archive_stamp(db),"reference policy changed")
    relative=targetkey[len(rootkey):]
    # Independent native fixed-policy evaluator on the exact root and target.
    # Compare every live combo, action value and reach, not merely game ID.
    native=policy_views.PolicyMetrics(db);selected=None
    for r in evaluate(game,policy):
        key=rootkey+tuple(r["path"])
        saved=db.policy_summary(key)
        _check(_close(r["absoluteReach"],saved["absoluteReach"]/initial["absoluteReach"]) and
               _close(r["frequencies"],saved["frequencies"]) and r["actor"]==saved["actor"] and
               r["actions"]==saved["actions"],"exact reference position/reach mismatch")
        if tuple(r["path"]) in ((),relative):
            for seat in (0,1):
                expected=policy_views.metric_query(db,native,key,seat)
                _check(_close(r["ev"],expected["node"]["ev"]) and _close(r["eq"],expected["node"]["eq"]),
                       "reference fixed-policy value mismatch")
                for a,b in zip(r["rows"][seat],expected["rows"],strict=True):
                    _check(a["combo"]==b["combo"] and all(_close(a[k],b[k]) for k in
                           ("strategy","reach","opponentMass","jointMass","ev","eq","actionEv")),
                           "reference physical row or fixed-policy value mismatch")
            if tuple(r["path"])==relative:selected=r
    _check(selected is not None and selected["frequencies"] is not None,"lock target unreachable")
    _check(source_stamp==policy_views.archive_stamp(db),"reference changed during evaluation")
    return game,policy,selected,cost


def _request(report,rule):
    rows=report["rows"][report["actor"]];live={r["combo"]:r["jointMass"] for r in rows if r["jointMass"]>0}
    _check(live,"no compatible live combinations")
    if rule["kind"]=="manual":
        request=locks.manual(report,rule["rows"])
        _check(request["rows"].keys()<=live.keys(),"cannot lock blocked or zero-reach combo")
        affected=request["rows"].keys()
    else:
        args=dict(action=rule["action"],delta_pp=rule["deltaPp"])
        if rule["kind"]=="ev":request=locks.plan(report,temperature=rule["temperature"],**args)
        elif rule["kind"]=="aggregate":request=locks.aggregate(report,**args)
        else:raise ValueError("unknown river lock rule")
        affected=live.keys()
    return request,len(affected),fsum(live[k] for k in affected)/fsum(live.values())


def handle(db,q,*,memory_bytes,output=None,budget=Budget(),cancel=None):
    """Preview or explicit constrained solve. Output is a new policy-only archive."""
    _check(q["action"] in ("preview","solve"),"invalid river lock action")
    def checked():
        if cancel is not None and cancel():raise InterruptedError("river lock cancelled")
    checked()
    game,reference,report,cost=reference_window(db,q,memory_bytes=memory_bytes)
    request,affected,mass=_request(report,q["rule"])
    path=tuple(report["path"]);actor=report["actor"]
    frozen=[list(path[:i]) for i in range(len(path)) if (request["kind"]=="aggregate" or q["mode"]=="response")
            and at(game,path[:i]).actor==actor]
    result=dict(referenceStudyId=q["studyId"],referenceRoot=q["root"],referencePath=q["path"],referencePolicy="exact",
                referenceEncoding=db.meta["strategyEncoding"],referencePolicySha256=db.meta["provenance"]["policySha256"],
                gameId=game.identity(),mode=q["mode"],rootBoard=list(game.root.board),board=report["board"],
                actor=actor,actions=report["actions"],frequencies=report["frequencies"],path=list(path),cost=cost,
                reportSha256=request["reportSha256"],affectedCombos=affected,affectedMass=mass,
                target=request.get("target"),rounds=cost["rounds"],
                frozenAncestors=[q["root"]+prefix for prefix in frozen],frozenAncestorsRelative=frozen)
    if q["action"]=="preview":return result
    _check(output is not None and Path(output).is_absolute() and not Path(output).exists(),"new absolute derived archive required")
    checked()
    locked,diagnostics=solve(game,reference,[request],rounds=cost["rounds"],mode=q["mode"])
    checked()
    # Recheck exact row constraints at actual solver output, not just returned diagnostics.
    if request["kind"] in ("manual","plan"):
        for combo,row in request["rows"].items():
            index=game.hands[actor].index(combo)
            for label,value in row.items():
                _check(abs(locked[path][index,report["actions"].index(label)]-value)<=1e-10,"locked output probability drift")
    for name in ("restricted","unlocked"):
        metric=diagnostics[name]
        _check(metric["halfNashConvBb"]>=-1e-10,"invalid constrained quality")
    source=dict(game.source,algorithm=diagnostics["algorithm"],rounds=diagnostics["rounds"],
                referenceReportSha256=request["reportSha256"],constraintSha256=_hash(request))
    # Hash the exact request and preserve derived quality scalars/targets;
    # no per-node value planes, hand EV/EQ or terminal matrices are serialized.
    summary=dict(mode=q["mode"],lockedRows=len(request.get("rows",{})) if "rows" in request else affected,
                 affectedCombos=affected,frozenAncestors=frozen,targets=diagnostics["targets"],
                 restricted=dict(halfNashConvPctPot=max(0.,diagnostics["restricted"]["halfNashConvPctPot"]),halfNashConvBb=max(0.,diagnostics["restricted"]["halfNashConvBb"])),
                 unlocked=dict(halfNashConvPctPot=max(0.,diagnostics["unlocked"]["halfNashConvPctPot"]),halfNashConvBb=max(0.,diagnostics["unlocked"]["halfNashConvBb"])))
    meta=dict(gameId=game.identity(),contextId=_hash([db.meta["contextId"],q["root"]]),scope="complete-subtree",
              mode=q["mode"],currency="bb",units=UNITS,analysis="riverline-policy-evaluation/2",
              game=dict(board=list(game.root.board),potBb=game.pot,paidBb=list(game.root.paid),
                        hands=game.hands,weights=[side.tolist() for side in game.weights]),provenance=source,
              nodeLock=summary,constraint=request)
    if "target" in request:
        # Necessary audit evidence for original reference-weight aggregate.
        # Derived reach may legitimately change; do not conflate it.
        meta["constraintEvidence"]=dict(referenceJointMass=[r["jointMass"] for r in report["rows"][actor]])
    result.update(save_window(output,game,locked,meta,budget=budget,cancel=cancel),quality=diagnostics,
                  targetIntent="complete-strategy-only",layout=LAYOUT,strategyEncoding=ENCODING)
    return result
