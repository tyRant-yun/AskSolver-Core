"""Reproducible tiny public river fixture with actual CLI preview and solve."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys
import zipfile
from .test_policy_lock import RiverPolicyLock
from . import policy_archive
from .policy_window import PolicyWindow

def main():
    parser=ArgumentParser();parser.add_argument("output",type=Path);args=parser.parse_args()
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    tester=RiverPolicyLock()
    reference,digest=tester.cpu(folder,5)
    with policy_archive.open_policy(reference,digest) as db:
        q=tester.q(db,[1],[1],"response")
        nodes=db.meta["provenance"]["nodes"]
    source_sha=sha256(reference.read_bytes()).hexdigest()
    command=[sys.executable,"-B","-m","study.policy_lock_cli",str(reference),digest,
             "--source-nodes",str(nodes),"--memory-bytes",str(1<<30)]
    def call(q):
        out=subprocess.run(command,input=json.dumps(q),capture_output=True,text=True,check=True,timeout=30)
        return json.loads(out.stdout)["result"]
    preview=call(q)
    output=folder/"locked.rls"
    solved=call(dict(q,action="solve",output=str(output)))
    assert sha256(reference.read_bytes()).hexdigest()==source_sha
    with PolicyWindow(output,solved["manifestSha256"]) as db:
        assert db.verify()
        strategy=db.summary([]);metric=db.metric_report([])
        proof=dict(reference=dict(file=reference.name,digest=digest,sha256=source_sha,nodes=nodes),
                   derived=dict(file=output.name,digest=solved["manifestSha256"],sha256=sha256(output.read_bytes()).hexdigest(),
                                nodes=solved["nodes"]),request=q,preview=preview,solved=solved,strategy=strategy,
                   metrics={k:v for k,v in metric.items() if k!="rows"})
    (folder/"proof.json").write_text(json.dumps(proof,indent=2,allow_nan=False))
    zip_path=folder.with_name(folder.name+".zip")
    with zipfile.ZipFile(zip_path,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for fp in (reference,output,folder/"proof.json"):z.write(fp,fp.name)
    print(json.dumps({"reference":digest,"derived":solved["manifestSha256"],"zip":str(zip_path.name),
                      "sha256":sha256(zip_path.read_bytes()).hexdigest()},indent=2))
if __name__=="__main__":main()
