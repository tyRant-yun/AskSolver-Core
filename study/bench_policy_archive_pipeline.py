"""Public frozen-policy compression benchmark, never takes user inputs.

Run `python -B -m study.bench_policy_archive_pipeline <fresh-output>`.
Each case is a fresh process over the same generated policy bytes; no training.
"""
from hashlib import file_digest
from types import ModuleType
from pathlib import Path
from time import perf_counter,process_time
import ctypes
import json
import os
import subprocess
import sys

from . import codec, policy_archive
from .test_policy_archive_pipeline import public_spool


def peak_rss():
    if os.name=="nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[
                (x,ctypes.c_size_t) for x in ("peakRss","rss","peakPaged","paged","peakNonPaged",
                    "nonPaged","pagefile","peakPagefile","private")]
        c=Counters();c.cb=ctypes.sizeof(c)
        kernel=ctypes.windll.kernel32;kernel.GetCurrentProcess.restype=wintypes.HANDLE
        query=ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        if query(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):
            return dict(method="OS process high water, fresh case",rssBytes=int(c.peakRss),
                        privateCommitBytes=int(c.peakPagefile))
    elif sys.platform.startswith("linux"):
        import resource
        return dict(method="ru_maxrss fresh case",rssBytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return dict(method="unavailable",rssBytes=None)


def one(config):
    folder=Path(config["folder"]);source=folder/"source"
    frame=(folder/"frame.txt").read_bytes()
    with (source/"policy.f32").open("rb") as fp:
        digest=file_digest(fp,"sha256").hexdigest()
    dest=folder/(config["name"]+".rls")
    impl=policy_archive
    if config["legacy"]:
        # Same original source commit and codec; do not mutate the checkout.
        impl=ModuleType("study._policy_legacy")
        impl.__package__="study"
        code=subprocess.check_output(["git","show","05ba540:study/policy_archive.py"])
        exec(compile(code,"policy_archive-05ba540","exec"),impl.__dict__)
    cpu=process_time();start=perf_counter()
    kwargs=dict(level=config["level"])
    if not config["legacy"]:
        kwargs.update(workers=config["workers"],verify_chunks=config["inline"],queue_bytes=192*(1<<20))
    result=impl.save_policy(frame,source,dest,{"policySha256":digest},**kwargs)
    save_wall=perf_counter()-start;save_cpu=process_time()-cpu
    verify_stats={}
    with policy_archive.open_policy(dest,result["manifestSha256"]) as db:
        t=perf_counter();byte_receipt=db._blocks.verify_compressed();byte_wall=perf_counter()-t
        t=perf_counter()
        check=db._blocks.verify(workers=config["workers"],timings=verify_stats)
        full_wall=perf_counter()-t
        assert check and byte_receipt["compressedShaVerified"] and not byte_receipt["decodedPolicyVerified"]
    with dest.open("rb") as fp:
        archive_sha=file_digest(fp,"sha256").hexdigest()
    report=dict(config=config,sourceSha256=digest,sourceBytes=(source/"policy.f32").stat().st_size,
        archiveSha256=archive_sha,manifestSha256=result["manifestSha256"],archiveBytes=dest.stat().st_size,
        saveWallSeconds=save_wall,saveCpuSeconds=save_cpu,byteVerifyWallSeconds=byte_wall,
        fullVerifyWallSeconds=full_wall,verifyStats=verify_stats,saveTimings=result["saveTimings"],
        writerVerification=result.get("writerVerification"),memory=peak_rss())
    dest.unlink()
    print(json.dumps(report,allow_nan=False))


def main():
    if sys.argv[1]=="--case":
        one(json.loads(sys.argv[2]));return
    folder=Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    frame=public_spool(folder/"source",(64,96))
    (folder/"frame.txt").write_bytes(frame)
    cases=[]
    for level in (1,5):
        cases.append(dict(name=f"legacy-l{level}",legacy=True,level=level,workers=1,inline=False))
        for n in (1,2,4):
            cases.append(dict(name=f"parallel-{n}-l{level}",legacy=False,level=level,workers=n,inline=False))
    for n in (2,4):
        cases.append(dict(name=f"inline-{n}-l1",legacy=False,level=1,workers=n,inline=True))
    runs=[]
    for case in cases:
        case.update(folder=str(folder))
        r=json.loads(subprocess.check_output([sys.executable,"-B","-m","study.bench_policy_archive_pipeline",
                    "--case",json.dumps(case)],text=True,timeout=60))
        runs.append(r)
        print(case["name"],r["saveWallSeconds"],r["archiveBytes"],r["fullVerifyWallSeconds"],flush=True)
    for level in (1,5):
        level_runs=[r for r in runs if r["config"]["level"]==level]
        assert len({r["archiveSha256"] for r in level_runs})==1
    assert len({r["sourceSha256"] for r in runs})==1
    result=dict(note="Synthetic exact same public frozen input; one run per case, no trained strategy; no extrapolation",
        codecBackend="python-zstandard" if codec.zstd else "stdlib/system zstd",
        all_same_level_archives_byte_exact=True,runs=runs)
    (folder/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
