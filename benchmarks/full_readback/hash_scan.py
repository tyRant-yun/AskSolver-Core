"""Structural-only stress with one 16 MiB block; intentionally not a semantic fixture."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

def fixture(directory):
    from paired import fixture as semantic_fixture
    from study.capacity import MAGIC, directory as read_directory
    from study.store import _encode
    archive, receipt = semantic_fixture(directory, (20, 24))
    target = directory/"structural.rls"
    with archive.open("rb") as reader, target.open("wb") as fp:
        obj, _, _ = read_directory(reader, receipt["manifestSha256"])
        reader.seek(8)
        fp.write(MAGIC)
        for entry in obj["blocks"]:
            g, r, size, _ = entry
            content = reader.read(size)
            if (g, r) == (1, 1):
                buf = bytes(1<<16)
                digest = sha256()
                for _ in range(256):
                    fp.write(buf)
                    digest.update(buf)
                entry[2:] = [len(buf)*256, digest.hexdigest()]
            else:
                fp.write(content)
        data = _encode(obj)
        digest = sha256(data).digest()
        fp.write(data + digest + len(data).to_bytes(8, "little") + MAGIC)
    return target, digest.hex()

PROBE = """
from study.store import open_study
from time import perf_counter
import json,sys,tracemalloc
with open_study(sys.argv[1],sys.argv[2]) as db:
    assert db.verify()
    times=[]
    for _ in range(5):
        t=perf_counter()
        assert db.verify()
        times.append(round(perf_counter()-t,6))
    tracemalloc.start()
    assert db.verify()
    print(json.dumps(dict(seconds=times,peakPythonBytes=tracemalloc.get_traced_memory()[1])))
"""

if __name__ == "__main__":
    from statistics import median
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    with TemporaryDirectory() as tmp:
        path, digest = fixture(Path(tmp))
        runs = {}
        for label, repo in (("base", Path(sys.argv[1]).resolve()), ("candidate", root)):
            result = json.loads(subprocess.check_output(
                [sys.executable, "-B", "-c", PROBE, str(path), digest], cwd=repo, timeout=40))
            result["medianSeconds"] = median(result["seconds"])
            runs[label] = result
        print(json.dumps(dict(archiveBytes=path.stat().st_size, syntheticBlockBytes=16<<20,
                              manifestSha256=digest, structuralOnly=True, runs=runs), indent=2))
