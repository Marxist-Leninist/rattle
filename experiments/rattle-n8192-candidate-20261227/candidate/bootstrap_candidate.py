#!/usr/bin/env python3
"""One fixed offline assembly on the already-running GTX1650 host's CPU.

Only two small source inputs and one receipt archive are transferred. No GPU
context or device kernel is created by this stage. Existing host authentication
and host-key verification are used without changing either.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time

BASE = Path(__file__).resolve().parent
REMOTE = "/tmp/codex-rattle-n8192-candidate-20261227"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-p", "45201", "-i", "/root/.ssh/id_ed25519", "root@15.218.220.194"]
SCP = ["scp", "-q", "-o", "BatchMode=yes", "-P", "45201", "-i", "/root/.ssh/id_ed25519"]
INPUTS = {
    "assemble_candidate.py":"6b01d8880d8047a7285dd0f6f9ce23b7432b793b00114ab263825571ea2d8b10",
    "candidate.ptx":"87743b660ada2100607680f465eb56e26df232dee289e678cda4619191776d62",
}
receipt = {"schema":"n8192-bootstrap-transfer-v1", "gpu_execution":False,
    "existing_instance_id":67907896, "new_rentals":0,"lifecycle_changes":0,
    "started_unix":time.time(),"transfers":[]}
for name,digest in INPUTS.items():
    p=BASE/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
subprocess.run(SSH+["mkdir -p "+REMOTE],check=True)
for name,digest in INPUTS.items():
    p=BASE/name
    subprocess.run(SCP+[str(p),"root@15.218.220.194:"+REMOTE+"/"+name],check=True)
    receipt["transfers"].append({"name":name,"direction":"to_existing_GPU_host_CPU","bytes":p.stat().st_size,"sha256":digest})
result=subprocess.run(SSH+["python3 "+REMOTE+"/assemble_candidate.py"],capture_output=True,text=True)
(BASE/"bootstrap.stdout").write_text(result.stdout)
(BASE/"bootstrap.stderr").write_text(result.stderr)
subprocess.run(SCP+["root@15.218.220.194:"+REMOTE+"/assembly_output.tar.gz",str(BASE/"assembly_output.tar.gz")],check=True)
p=BASE/"assembly_output.tar.gz"
receipt["transfers"].append({"name":p.name,"direction":"from_existing_GPU_host_CPU","bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
allowed={"assembly_receipt.json","candidate_specs.json","fwd_n8192_candidate.cubin","fwd_n8192_candidate.sass","ptxas.log"}
with tarfile.open(p,"r:gz") as tf:
    for member in tf.getmembers():
        assert member.isfile() and member.name in allowed
        assert not (BASE/member.name).exists(), "refuse existing output: "+member.name
        (BASE/member.name).write_bytes(tf.extractfile(member).read())
receipt.update({"assembly_returncode":result.returncode,"finished_unix":time.time(),
    "explicit_payload_bytes":sum(t["bytes"] for t in receipt["transfers"]),
    "rate_usd_per_gb_both_directions":0.0026041667,
    "rate_usd_per_tb_using_1024":2.6666667008,
    "authorized_rate_ceiling_usd_per_tb":25,
    "cost_limitations":"Exact explicit SCP payload only; control/SSH/protocol traffic and provider rounding unmeasured; estimate is not invoice."})
receipt["estimated_payload_cost_usd_using_gib"]=receipt["explicit_payload_bytes"]/1024**3*receipt["rate_usd_per_gb_both_directions"]
(BASE/"bootstrap_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps({"assembly":json.loads((BASE/"assembly_receipt.json").read_text()),"transfer":receipt}),flush=True)
raise SystemExit(result.returncode)
