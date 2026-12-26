"""Experimental reached-range equity query. No future policy traversal.

Separate contract from fixed-policy-lazy/1's combined metric-range: EV and
action EV are unknown, known showdown equity may legitimately be zero.
No persistence; authenticated immutable archive is checked before/after.
"""
from collections import OrderedDict
from ctypes import c_int, c_void_p
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from threading import RLock

import numpy as np

from cuda.worker.game import DECK

from . import reports
from .policy_views import (
    MAX_EQUITY_CACHE_BYTES, MAX_WORK_BYTES, MIB, ResourceBudgetExceeded,
    _cancel, _check_projection_source, _host_room, archive_stamp, evaluator_identity,
)
from .stream_eval import _library, _cancel_callback
from .stream_reader import _opponents

EQUITY_METHOD = "fixed-reached-equity-native/1"


def _boards(p, game):
    board = sum(1 << DECK.index(card) for card in p.board)
    remaining = [c for c in game.cards if not board & (1 << c)]
    needed = 5-len(p.board)
    return [board] + ([board | sum(1 << c for c in cards)
                       for cards in combinations(remaining,needed)] if needed else [])


class PolicyEquity:
    """One archive; cached vector is shared between seats, bounded by bytes."""
    def __init__(self, db, *, limit=MAX_WORK_BYTES, cache_bytes=MAX_EQUITY_CACHE_BYTES):
        if type(limit) is not int or not 0 < limit <= MAX_WORK_BYTES:
            raise ValueError("invalid equity memory budget")
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= MAX_EQUITY_CACHE_BYTES:
            raise ValueError("invalid equity cache budget")
        if db.meta.get("analysisProfile") != "fixed-policy-lazy/1":
            raise ValueError("expected lossless fixed policy")
        self.db, self.limit, self.cache_bytes = db,limit,cache_bytes
        self.stamp=archive_stamp(db)
        self.source=db._blocks.digest
        self.evaluator=sha256((EQUITY_METHOD+evaluator_identity()).encode()+Path(__file__).read_bytes()).hexdigest()
        self.lock=RLock()
        self.cache=OrderedDict()
        self.used=0
        self.native_calls=0

    def read(self,path,cancel=None):
        key=(self.source,self.evaluator,self.db._key(path))
        _cancel(cancel)
        with self.lock:
            _cancel(cancel)
            if archive_stamp(self.db)!=self.stamp:
                raise ValueError("equity archive changed")
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key], True
            db=self.db
            p=db._position(key[-1])
            width=sum(db._game.widths)
            # Count before creating rank boards. 64B/slot includes native
            # Hand vector, rank sorting and Python/NumPy descriptor overhead.
            nboard={3:1177,4:49,5:1}[len(p.board)]
            fold = db._node(p.index).kind == "f"
            # Folds skip ranking but still need the FP32 and FP64 output vectors.
            estimate = width*(4+8) if fold else 64*nboard*width+64*width+16*MIB
            if estimate > min(self.limit, _host_room()):
                raise ResourceBudgetExceeded("reached equity exceeds resource budget")
            values=np.zeros(width,"<f4")
            masses=np.zeros(width,"<f8")
            if not fold:
                boards=np.asarray(_boards(p,db._game),"<u8")
                if len(boards)!=nboard:
                    raise ValueError("invalid reached equity board domain")
                hands=np.asarray([*db._game.masks[0],*db._game.masks[1]],"<u8")
                weights=np.asarray([*p.reach[0],*p.reach[1]],"<f8")
                f=_library().reached_equity
                f.argtypes=[c_int]*3+[c_void_p]*6
                f.restype=c_int
                interrupt=_cancel_callback(cancel)
                self.native_calls+=1
                result=f(*db._game.widths,nboard,*(x.ctypes.data for x in
                    (hands,boards,weights,values,masses)),interrupt)
                if result==2:
                    raise InterruptedError("reached equity cancelled")
                if result:
                    raise ValueError("invalid reached equity query")
            _cancel(cancel)
            if archive_stamp(db)!=self.stamp or not np.isfinite(values).all() or not np.isfinite(masses).all():
                raise ValueError("invalid or changed reached equity")
            if np.any(values<0) or np.any(values>1) or np.any(masses<0):
                raise ValueError("invalid reached equity domain")
            # Consumer receives readonly arrays; cache isn't mutable by callers.
            values.flags.writeable=False
            masses.flags.writeable=False
            result=(values,masses,estimate)
            size=values.nbytes+masses.nbytes
            while self.cache and self.used+size>self.cache_bytes:
                _,old=self.cache.popitem(last=False)
                self.used-=old[0].nbytes+old[1].nbytes
            if size<=self.cache_bytes:
                self.cache[key]=result
                self.used+=size
            return result,False


class _EquityReports:
    def __init__(self,db,cache,path,result,cancel=None):
        self.db,self.meta,self.cache,self.cancel=db,db.meta,cache,cancel
        self.path,self.result=db._key(path),result
    def summary(self,path):
        db=self.db
        _cancel(self.cancel)
        if db._key(path)!=self.path:
            raise ValueError("equity projection path mismatch")
        s=db.policy_summary(path)
        values,masses,_=self.result
        p=db._position(db._key(path))
        masks=db._game.masks
        joint=[[w*o for w,o in zip(p.reach[seat],_opponents(masks[seat],masks[1-seat],p.reach[1-seat],p.dead))]
               for seat in (0,1)]
        eq=[]
        offset=0
        for seat in (0,1):
            w=joint[seat]
            size=len(w)
            if db._node(p.index).kind=="f" or not sum(w):
                eq.append(None)
            else:
                if np.any((np.asarray(w)>0)&(masses[offset:offset+size]<=0)):
                    raise ValueError("reached equity compatible mass mismatch")
                eq.append(float(np.dot(w,values[offset:offset+size])/sum(w)))
            offset+=size
        return dict(s,ev=[None,None],eq=eq,valueStatus="equity-ready")
    def page(self,path,seat,start=0):
        page=self.db.policy_page(path,seat,start)
        s=self.summary(path)
        values,masses,_=self.result
        offset=self.db._game.widths[0] if seat else 0
        for j,row in enumerate(page["rows"],start):
            row.update(ev=None,eq=None,actionEv=None)
            if row["jointMass"] and s["eq"][seat] is not None:
                if masses[offset+j]<=0:
                    raise ValueError("reached equity compatible mass mismatch")
                row["eq"]=float(values[offset+j])
        return dict(page,**s)


def equity_query(db,cache,path,seat=0,cancel=None):
    _check_projection_source(db, cache)
    result,hit=cache.read(path,cancel)
    _,_,estimate=result
    report=reports.range_report(_EquityReports(db,cache,path,result,cancel),path,seat)
    _cancel(cancel)
    _check_projection_source(db, cache)
    return dict(report,evaluation=dict(method=EQUITY_METHOD,archiveSha256=cache.source,
                evaluatorSha256=cache.evaluator,cacheHit=hit,estimatedBytes=estimate))
