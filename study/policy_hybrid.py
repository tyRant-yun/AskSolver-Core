"""Experimental cooperative policy-value scheduler for a single immutable Study.

It owns a single evaluator thread (no competing dense scratch), coalesces
exact node jobs across UI/AI seats, pauses or preempts background work at
native cancellation checks, and keeps only byte-bounded encoded answers.
No cache file, training, new archive or authorization bypass. A Product
host authenticates the archive/consumer and must enforce scope before using
this local API. This prototype batches requested nodes, not every physical
descendant's value output; completed flop frontiers accelerate late flop
queries and expose true bank progress independently of selected-node state.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import json
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

from .policy_views import (
    PolicyMetrics, ResourceBudgetExceeded, HostSampleFailed, _Workspace, archive_stamp, metric_query,
    MAX_WIRE_BYTES, MAX_CACHE_BYTES, MAX_EQUITY_CACHE_BYTES, MIB,
)
from .policy_equity import PolicyEquity, equity_query

MAX_RESULT_BYTES=8*MIB
MAX_RESULT_ENTRIES=24
MAX_ACTIVE_JOBS=16
MAX_SUBSCRIPTIONS=128
METRICS=("equity","ev","action-ev","values","attribution")


@dataclass
class _Subscription:
    job: str
    consumer: str
    seat: int
    metric: str
    foreground: bool
    sequence: int
    cancelled: bool=False
    reused: bool=False


@dataclass
class _Job:
    id: str
    path: tuple
    lane: str
    subscriptions: set=field(default_factory=set)
    status: str="queued"
    error: str | None=None
    limit_detail: dict | None=None
    banks: int=0
    total_banks: int=0
    attempts: int=0
    preemptions: int=0
    ready_fields: tuple | None=None


class _Computed:
    """Range projection may need multiple pages, never repeat native replay."""
    def __init__(self,cache,path,result,hit):
        self.path=tuple(path)
        self.result=result
        self.hit=hit
        self.source,self.evaluator,self.stamp=cache.source,cache.evaluator,cache.stamp
    def read(self,path,cancel=None):
        if cancel and cancel():
            raise InterruptedError("projection cancelled")
        if tuple(path)!=self.path:
            raise ValueError("hybrid projection path mismatch")
        return self.result,self.hit


class PolicyHybrid:
    def __init__(self,db,*,work_bytes=None,result_bytes=MAX_RESULT_BYTES):
        if work_bytes is not None and (type(work_bytes) is not int or not 0<work_bytes<=MAX_WIRE_BYTES):
            raise ValueError("invalid hybrid workspace budget")
        if type(result_bytes) is not int or not 0<result_bytes<=MAX_RESULT_BYTES:
            raise ValueError("invalid hybrid result budget")
        # Reserve all possible retained caches up front. Native admission also
        # checks the OS physical + commit headroom before incremental scratch.
        reserve=MAX_CACHE_BYTES+MAX_EQUITY_CACHE_BYTES+result_bytes
        prefix=len(db._tree.frontier)*sum(db._game.widths)*8
        # An unaffordable retained prefix must not disable EQ and local reads.
        if work_bytes is None or work_bytes >= reserve+prefix+16*MIB:
            reserve+=prefix
        budget = _Workspace(work_bytes, reserve)
        if budget.limit<=0:
            raise ResourceBudgetExceeded("hybrid retained caches exceed workspace budget", "VALUE_LIMIT_WORKSPACE",
                                         stage="workspace",unit="bytes",required=reserve+1,limit=work_bytes)
        self.db,self.stamp=db,archive_stamp(db)
        self.metrics=PolicyMetrics(db,limit=budget)
        self.equity=PolicyEquity(db,limit=budget)
        self.source=self.metrics.source
        self.result_limit=result_bytes
        self.used=0
        self.results=OrderedDict()
        self.jobs={}
        self.by_key={}
        self.subscriptions={}
        self.sequence=0
        self.cv=Condition()
        self.closed=False
        self.background_paused=False
        self.running=None
        self.executions=0
        self.worker=Thread(target=self._run,name="policy-hybrid",daemon=True)
        self.worker.start()

    def _assert_open(self):
        if self.closed:
            raise ValueError("hybrid scheduler closed")
        if archive_stamp(self.db)!=self.stamp:
            raise ValueError("hybrid source archive changed")

    def _active(self,job):
        return [self.subscriptions[s] for s in job.subscriptions
                if s in self.subscriptions and not self.subscriptions[s].cancelled]

    def _priority(self,job):
        active=self._active(job)
        # Latest foreground wins. Background FIFO among different targets.
        if not active:
            return (-1,0)
        front=[x.sequence for x in active if x.foreground]
        return (1,max(front)) if front else (0,-min(x.sequence for x in active))

    def _eligible(self,job):
        tier,_=self._priority(job)
        return job.status in ("queued","paused") and (tier==1 or tier==0 and not self.background_paused)

    def _cleanup(self,job):
        if job.subscriptions or job.id in self.results or job.status=="running":
            return
        self.jobs.pop(job.id,None)
        key=(job.path,job.lane)
        if self.by_key.get(key)==job.id:
            self.by_key.pop(key,None)

    def _cancel_locked(self,token):
        sub=self.subscriptions[token]
        if sub.cancelled:
            return
        sub.cancelled=True
        job=self.jobs[sub.job]
        if not self._active(job) and job.status in ("queued","paused"):
            job.status="cancelled"
        self.cv.notify_all()

    def request(self,path,seat,metric,consumer,*,priority="foreground",replace=False):
        if type(seat) is not int or seat not in (0,1) or metric not in METRICS:
            raise ValueError("invalid hybrid metric or seat")
        if type(consumer) is not str or not 0<len(consumer)<=80 or priority not in ("foreground","background"):
            raise ValueError("invalid hybrid consumer or priority")
        path=self.db._key(path)
        lane=f"attribution{seat}" if metric=="attribution" else "equity" if metric=="equity" else "values"
        key=(path,lane)
        with self.cv:
            self._assert_open()
            if replace:
                # Replacing a single UI selection doesn't cancel independent
                # AI subscriptions or an authorized independent background job.
                for token,sub in list(self.subscriptions.items()):
                    if sub.consumer==consumer and sub.foreground==(priority=="foreground"):
                        self._cancel_locked(token)
            if len(self.subscriptions)>=MAX_SUBSCRIPTIONS:
                # Keep cancellation receipts until bounded metadata pressure;
                # never evict a live AI/background waiter.
                for token,sub in list(self.subscriptions.items()):
                    if sub.cancelled:
                        old=self.jobs[sub.job]
                        old.subscriptions.discard(token)
                        del self.subscriptions[token]
                        self._cleanup(old)
                    if len(self.subscriptions)<MAX_SUBSCRIPTIONS:
                        break
                else:
                    if len(self.subscriptions)>=MAX_SUBSCRIPTIONS:
                        raise ResourceBudgetExceeded("hybrid subscription limit")
            existing=self.jobs.get(self.by_key.get(key))
            reusable=(existing is not None and existing.status in ("queued","running","paused","ready")
                      and (existing.status!="ready" or existing.id in self.results))
            if not reusable:
                if sum(x.status in ("queued","running","paused") for x in self.jobs.values())>=MAX_ACTIVE_JOBS:
                    raise ResourceBudgetExceeded("hybrid pending target limit")
                job=_Job(uuid4().hex,path,lane,status="paused" if self.background_paused and priority=="background" else "queued")
                self.by_key[key]=job.id
                self.jobs[job.id]=job
            else:
                job=existing
            self.sequence+=1
            token=uuid4().hex
            sub=_Subscription(job.id,consumer,seat,metric,priority=="foreground",self.sequence,
                              reused=reusable)
            self.subscriptions[token]=sub
            job.subscriptions.add(token)
            if job.id in self.results:
                self.results.move_to_end(job.id)
            self.cv.notify_all()
            return token

    def start_background(self,paths,consumer="background"):
        """Bounded explicit requested-target set, not an all-node claim."""
        unique=list(dict.fromkeys(self.db._key(p) for p in paths))
        if not unique or len(unique)>MAX_ACTIVE_JOBS:
            raise ValueError("invalid background target count")
        tokens=[]
        try:
            for path in unique:
                tokens.append(self.request(path,0,"values",consumer,priority="background"))
        except BaseException:
            for token in tokens:
                self.release(token)
            raise
        return tokens

    def pause_background(self):
        with self.cv:
            self.background_paused=True
            for job in self.jobs.values():
                if job.status=="queued" and self._priority(job)[0]==0:
                    job.status="paused"
            self.cv.notify_all()

    def resume_background(self):
        with self.cv:
            self.background_paused=False
            self.cv.notify_all()

    def cancel(self,token):
        with self.cv:
            self._cancel_locked(token)

    def release(self,token):
        """Release only this waiter. Valid shared result may remain cached."""
        with self.cv:
            self._cancel_locked(token)
            sub=self.subscriptions.pop(token)
            job=self.jobs[sub.job]
            job.subscriptions.discard(token)
            self._cleanup(job)
            self.cv.notify_all()

    def _state(self,token):
        sub=self.subscriptions[token]
        job=self.jobs[sub.job]
        # Cancelled subscriptions remain explicitly distinct even if another
        # waiter completes the shared job. Release is the explicit forget.
        status="cancelled" if sub.cancelled else job.status
        if status=="ready" and job.id not in self.results:
            status="evicted"
        readiness={"equity":"deferred","ev":"deferred","action-ev":"deferred"}
        if status=="ready" and job.ready_fields is not None:
            readiness.update(job.ready_fields[sub.seat])
        return dict(jobId=job.id,status=status,error=job.error,
                    archiveSha256=self.source,physicalPath=list(job.path),seat=sub.seat,
                    requested=sub.metric,readiness=readiness,
                    evaluatorSha256=(self.equity.evaluator if job.lane=="equity" else self.metrics.evaluator),
                    bankProgress={"completed":job.banks,"total":job.total_banks},
                    attempts=job.attempts,preemptions=job.preemptions,shared=sub.reused,
                    **({"limitDetail": job.limit_detail.copy()} if status=="resource-limit" and job.limit_detail else {}))

    def state(self,token):
        with self.cv:
            self._assert_open()
            return self._state(token)

    def wait(self,token,timeout=10):
        deadline=monotonic()+timeout
        with self.cv:
            while True:
                self._assert_open()
                state=self._state(token)
                if state["status"] in ("ready","cancelled","resource-limit","failed","evicted"):
                    return state
                left=deadline-monotonic()
                if left<=0:
                    raise TimeoutError("hybrid wait timeout")
                self.cv.wait(left)

    def result(self,token):
        with self.cv:
            self._assert_open()
            state=self._state(token)
            if state["status"]!="ready":
                return None
            job=self.jobs[self.subscriptions[token].job]
            self.results.move_to_end(job.id)
            data=self.results[job.id][self.subscriptions[token].seat]
        # Encoded immutable bytes avoid holding duplicate Python row graphs.
        return json.loads(data)

    def background_status(self,tokens):
        with self.cv:
            self._assert_open()
            states=[self._state(x) for x in tokens]
        return dict(requestedTargets=len(states),readyTargets=sum(x["status"]=="ready" for x in states),
                    activeTargets=sum(x["status"] in ("queued","running","paused") for x in states),
                    coverage="requested-targets-only",complete=all(x["status"]=="ready" for x in states),
                    targets=states)

    def _interrupt(self,job):
        with self.cv:
            if self.closed or not self._active(job):
                return True
            priority=self._priority(job)
            if priority[0]==0 and self.background_paused:
                return True
            return any(self._eligible(other) and self._priority(other)>priority
                       for other in self.jobs.values() if other is not job)

    def _progress(self,job,done,total):
        with self.cv:
            job.banks,job.total_banks=done,total
            self.cv.notify_all()

    def _evaluate(self,job):
        cancel=lambda:self._interrupt(job)
        if job.lane in ("attribution0","attribution1"):
            from .analysis import policy_attribution
            seat=int(job.lane[-1])
            result=policy_attribution(self.db,self.metrics,job.path,seat,cancel)
            pair=[b"null",b"null"]
            pair[seat]=json.dumps(result,separators=(",",":"),allow_nan=False).encode()
            # This subscription carries no equity or per-action EV table.
            return tuple(pair),({},{})
        if job.lane=="equity":
            raw,hit=self.equity.read(job.path,cancel)
            fixed=_Computed(self.equity,job.path,raw,hit)
            query=equity_query
        else:
            if all(type(s) is int for s in job.path) and len(self.db._game.board)==3:
                self._progress(job,self.metrics.frontiers.completed,self.db._tree.groups)
            with self.cv:
                focused = bool(job.path and self._priority(job)[0] == 1)
            raw,hit=self.metrics.read(job.path,cancel,
                       progress=lambda d,n:self._progress(job,d,n),cooperative=True,focused=focused)
            fixed=_Computed(self.metrics,job.path,raw,hit)
            query=metric_query
        pair=[]
        fields=[]
        for seat in (0,1):
            if cancel():
                raise InterruptedError("hybrid target preempted")
            result=query(self.db,fixed,job.path,seat,cancel)
            node=result["node"]
            ready={"equity":"ready" if node["eq"][seat] is not None else "unavailable"}
            if job.lane=="values":
                ready["ev"]="ready" if node["ev"][seat] is not None else "unavailable"
                ready["action-ev"]=("not-applicable" if node["actor"]!=seat else
                    "ready" if any(r["actionEv"] is not None for r in result["rows"]) else "unavailable")
            fields.append(ready)
            pair.append(json.dumps(result,separators=(",",":"),allow_nan=False).encode())
        return tuple(pair),tuple(fields)

    def _publish(self,job,pair,fields):
        size=sum(map(len,pair))
        if size>self.result_limit:
            raise ResourceBudgetExceeded("hybrid response exceeds byte budget", "VALUE_LIMIT_RESULT",
                                         stage="result", unit="bytes", required=size, limit=self.result_limit)
        if archive_stamp(self.db)!=self.stamp:
            raise ValueError("hybrid source archive changed")
        while self.results and (self.used+size>self.result_limit or len(self.results)>=MAX_RESULT_ENTRIES):
            old_id,data=self.results.popitem(last=False)
            self.used-=sum(map(len,data))
            old=self.jobs[old_id]
            old.status="evicted"
            self._cleanup(old)
        self.results[job.id]=pair
        self.used+=size
        job.ready_fields=fields
        job.status="ready"
        job.error=None

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.closed or any(self._eligible(j) for j in self.jobs.values()))
                if self.closed:
                    return
                job=max((j for j in self.jobs.values() if self._eligible(j)),key=self._priority)
                self.running=job.id
                job.status="running"
                job.attempts+=1
                self.executions+=1
                self.cv.notify_all()
            try:
                pair,fields=self._evaluate(job)
                with self.cv:
                    if self.closed or not self._active(job):
                        job.status="cancelled"
                    elif self._interrupt(job):
                        # Result computation was valid, but new foreground
                        # work wins scheduling before projection publication.
                        job.status="queued"
                        job.preemptions+=1
                    else:
                        self._publish(job,pair,fields)
            except InterruptedError:
                with self.cv:
                    if self.closed or not self._active(job):
                        job.status="cancelled"
                    else:
                        job.preemptions+=1
                        job.status="paused" if self.background_paused and self._priority(job)[0]==0 else "queued"
            except (ResourceBudgetExceeded, MemoryError) as exc:
                with self.cv:
                    job.status="resource-limit"
                    job.error=exc.code if isinstance(exc, ResourceBudgetExceeded) else "VALUE_ALLOCATION_FAILED"
                    job.limit_detail=exc.detail if isinstance(exc, ResourceBudgetExceeded) else None
            except Exception as exc:
                with self.cv:
                    job.status="failed"
                    job.error="VALUE_HOST_SAMPLE_FAILED" if isinstance(exc, HostSampleFailed) else "VALUE_READ_FAILED"
            finally:
                with self.cv:
                    self.running=None
                    self._cleanup(job)
                    self.cv.notify_all()

    def close(self,timeout=10):
        with self.cv:
            self.closed=True
            self.cv.notify_all()
        self.worker.join(timeout)
        if self.worker.is_alive():
            # Caller must not close the underlying source while native read is
            # still active; a hosted implementation may terminate its process.
            raise TimeoutError("hybrid scheduler is still stopping")
        with self.cv:
            self.results.clear()
            self.used=0
            self.jobs.clear()
            self.by_key.clear()
            self.subscriptions.clear()
            self.metrics.cache.clear();self.metrics.used=0
            self.metrics.frontiers.sums=None;self.metrics.frontiers.completed=0
            self.equity.cache.clear();self.equity.used=0

# Explicit local hybrid-control JSONL transport. Source and reader mode are
# selected by a trusted host; the messages never carry a path on disk.
def serve_hybrid(db,source,sink,budget=None):
    from .view import _MAX_LINE,_decode,_encode,_error,_send
    import re
    token_re=re.compile(r"^[0-9a-f]{32}$")
    fields={
        "subscribe":({"path","seat","metric","consumer"},{"priority","replace"}),
        "state":({"subscription"},set()),
        "result":({"subscription"},set()),
        "cancel":({"subscription"},set()),
        "release":({"subscription"},set()),
        "background":({"paths"},{"consumer"}),
        "background-status":({"subscriptions"},set()),
        "pause-background":(set(),set()),
        "resume-background":(set(),set()),
    }
    engine=PolicyHybrid(db,work_bytes=budget)
    try:
        _send(sink,_encode(dict(ready=True,profile="fixed-policy-lazy/1",mode="hybrid",protocol="fixed-policy-hybrid/1")))
        while line:=source.readline(_MAX_LINE+1):
            try:
                if len(line)>_MAX_LINE:
                    while line and not line.endswith(b"\n"):
                        line=source.readline(_MAX_LINE+1)
                    raise ValueError("request line too long")
                req=_decode(line)
                if type(req) is not dict or type(req.get("op")) is not str or req["op"] not in fields:
                    raise ValueError("invalid hybrid operation")
                op=req["op"]
                required,optional=fields[op]
                actual=set(req)-{"op"}
                if not required<=actual<=required|optional:
                    raise ValueError("invalid hybrid fields")
                if "subscription" in req and (type(req["subscription"]) is not str or not token_re.fullmatch(req["subscription"])):
                    raise ValueError("invalid hybrid subscription")
                def valid_path(p):
                    return type(p) is list and len(p)<=24 and all(type(x) in (int,str) for x in p)
                if op=="subscribe":
                    if not valid_path(req["path"]) or type(req.get("replace",False)) is not bool:
                        raise ValueError("invalid hybrid path or replacement")
                    token=engine.request(req["path"],req["seat"],req["metric"],req["consumer"],
                                 priority=req.get("priority","foreground"),replace=req.get("replace",False))
                    out=dict(subscription=token)
                elif op=="state":
                    out=engine.state(req["subscription"])
                elif op=="result":
                    out=dict(result=engine.result(req["subscription"]))
                elif op in ("cancel","release"):
                    getattr(engine,op)(req["subscription"])
                    out=dict(ok=True)
                elif op=="background":
                    paths=req["paths"]
                    if type(paths) is not list or not 0<len(paths)<=MAX_ACTIVE_JOBS or not all(valid_path(p) for p in paths):
                        raise ValueError("invalid hybrid background targets")
                    out=dict(subscriptions=engine.start_background(paths,req.get("consumer","background")))
                elif op=="background-status":
                    tokens=req["subscriptions"]
                    if type(tokens) is not list or not 0<len(tokens)<=MAX_ACTIVE_JOBS or not all(type(t) is str and token_re.fullmatch(t) for t in tokens):
                        raise ValueError("invalid hybrid background subscriptions")
                    out=engine.background_status(tokens)
                elif op=="pause-background":
                    engine.pause_background()
                    out=dict(ok=True)
                else:
                    engine.resume_background()
                    out=dict(ok=True)
                result=_encode(out)
            except Exception as e:
                result=_encode(_error(e))
            _send(sink,result)
    finally:
        engine.close()
