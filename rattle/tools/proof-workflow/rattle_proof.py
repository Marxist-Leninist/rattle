#!/usr/bin/env python3
"""Single-file Rattle source + AnTT proof authoring; real proof compiler, no unproved fallback."""
import argparse, hashlib, json, os, pathlib, re, subprocess, sys, time
P=pathlib.Path
MAX_SRC=2*1024*1024
IDENT=re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
BEGIN="//%rattle proof Lib.antt"
END="//%rattle end"
PREFIX="//|"
def sha(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def parse(raw):
    if not 0<len(raw)<=MAX_SRC:raise ValueError("source size outside admitted range")
    text=raw.decode("utf-8",errors="strict")
    if "\x00" in text:raise ValueError("NUL in source")
    state=0; code=[]; proof=[]
    for line in text.splitlines(keepends=True):
        # The directive is recognized only as an exact whole source line.
        clean=line.rstrip("\r\n")
        if clean==BEGIN:
            if state!=0:raise ValueError("duplicate/nested proof block")
            state=1;code.append("\n");continue
        if clean==END:
            if state!=1:raise ValueError("unexpected proof terminator")
            state=2;code.append("\n");continue
        if state==1:
            if not clean.startswith(PREFIX):raise ValueError("proof lines must start //|")
            content=clean[len(PREFIX):]
            if content.startswith(" "):content=content[1:]
            proof.append(content+"\n");code.append("\n");continue
        if clean.startswith("//%rattle") or clean.startswith(PREFIX):raise ValueError("unexpected reserved directive")
        if state==2 and clean.strip():raise ValueError("proof block must be at end of source")
        code.append(line)
    if state!=2 or not "".join(proof).strip():raise ValueError("one nonempty complete proof block required")
    return "".join(code).encode(), "".join(proof).encode()
def path(x,kind):
    if not isinstance(x,str):raise ValueError("path must be string")
    p=P(x)
    if not p.is_absolute():raise ValueError("profile paths must be absolute")
    if kind=="dir" and not p.is_dir():raise ValueError("missing directory: "+x)
    if kind=="file" and not p.is_file():raise ValueError("missing file: "+x)
    return p
def treehash(p):
    # Do not follow directory symlinks. Pin explicit AnTT file links and target bytes.
    if p.is_symlink():raise ValueError("symlinked profile root: "+str(p))
    if p.is_file():return filehash(p)
    h=hashlib.sha256()
    for root,dirs,files in os.walk(p):
        dirs.sort();files.sort()
        for n in dirs:
            if (P(root)/n).is_symlink():raise ValueError("symlinked profile directory")
        for n in files:
            q=P(root)/n
            if not q.is_file():raise ValueError("nonregular profile file")
            if q.is_symlink() and q.suffix!=".antt":raise ValueError("unexpected file link")
            rel=q.relative_to(p).as_posix().encode()
            h.update(len(rel).to_bytes(8,"big"));h.update(rel)
            link=os.readlink(q).encode() if q.is_symlink() else b""
            h.update(len(link).to_bytes(8,"big"));h.update(link);h.update(bytes.fromhex(filehash(q)))
    return h.hexdigest()
def load_profile(profile):
    d=json.loads(profile.read_text(encoding="utf-8"))
    if set(d)!={"schema","compiler","interface","contracts","checked_logic","logic_hashes","logic","pins"} or d["schema"]!="rattle-proof-profile-v1":raise ValueError("invalid exact profile keys/schema")
    entries={k:path(d[k],"dir" if k=="checked_logic" else "file") for k in ("compiler","interface","contracts","checked_logic","logic_hashes")}
    logic=d["logic"]
    if not isinstance(logic,list) or not 1<=len(logic)<=128:raise ValueError("invalid logic list")
    names=set()
    for row in logic:
        if not isinstance(row,list) or len(row)!=2 or not isinstance(row[0],str) or not IDENT.fullmatch(row[0]) or row[0] in names:raise ValueError("duplicate or invalid logic name")
        names.add(row[0]);entries["logic:"+row[0]]=path(row[1],"dir")
    pins=d["pins"]
    if not isinstance(pins,dict) or set(pins)!=set(entries):raise ValueError("pin set mismatch")
    return d,entries
def actual_pins(entries):
    return {k:treehash(p) for k,p in entries.items()}
def atomic_json(p,d):
    tmp=p.with_name(p.name+".tmp")
    with open(tmp,"x",encoding="utf-8") as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def run(source,profile,out,crate,timeout):
    if not IDENT.fullmatch(crate) or crate in {"core","std","os","access","alloc","heap","global"}:raise ValueError("invalid application crate name")
    raw=source.read_bytes();code,proof=parse(raw)
    d,entries=load_profile(profile)
    before=actual_pins(entries)
    if before!=d["pins"]:raise ValueError("toolchain/dependency pin mismatch")
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    # One immutable input snapshot: source and proof are coupled to output provenance.
    (out/"source.rt").write_bytes(raw)
    (out/"program.rt").write_bytes(code)
    (out/"Lib.antt").write_bytes(proof)
    common=["--threads","1","--crate-name",crate,"--library-crates","core","--interface",str(entries["interface"]),"--contracts",str(entries["contracts"]),"--checked-logic",str(entries["checked_logic"]),"--logic-hashes",str(entries["logic_hashes"])]
    for name,folder in d["logic"]:common.extend(["--logic",name+"="+folder])
    common+=["--antt","Lib.antt="+str(out/"Lib.antt")]
    stages=[("theorem",out/"program.theorem",out/"program.rt"),("typing",out/"program.typing",out/"program.theorem")]
    receipt={"schema":"rattle-proof-receipt-v1","crate":crate,"source_sha256":sha(raw),"program_sha256":sha(code),"proof_sha256":sha(proof),"toolchain_pins":before,"stages":[],"scope":"theorem+MIR typing against pinned core contracts; no executable verdict","executable_verified":False}
    try:
        for step,artifact,inp in stages:
            start=time.monotonic()
            with open(out/(step+".log"),"xb") as log:
                result=subprocess.run([str(entries["compiler"]),step,"--output",str(artifact),*common,str(inp)],stdout=log,stderr=subprocess.STDOUT,cwd=out,check=False,timeout=timeout)
            receipt["stages"].append({"step":step,"exit":result.returncode,"elapsed_s":time.monotonic()-start})
            if result.returncode!=0 or not artifact.is_file() or artifact.stat().st_size==0:raise RuntimeError(step+" did not produce a checked artifact")
            receipt["stages"][-1]["artifact_sha256"]=filehash(artifact)
        if actual_pins(entries)!=before:raise RuntimeError("toolchain dependency changed during check")
        if filehash(out/"source.rt")!=sha(raw) or filehash(out/"program.rt")!=sha(code) or filehash(out/"Lib.antt")!=sha(proof):raise RuntimeError("source/proof snapshot changed during check")
        receipt["status"]="checked"
        atomic_json(out/"CHECKED.json",receipt)
        return 0
    except (OSError,subprocess.TimeoutExpired,RuntimeError,ValueError) as e:
        receipt["status"]="failed";receipt["reason"]=str(e)
        atomic_json(out/"FAILED.json",receipt)
        print("proof check failed: "+str(e),file=sys.stderr)
        return 1
def verify_receipt(out):
    receipt=json.loads((out/"CHECKED.json").read_text(encoding="utf-8"))
    if (receipt.get("schema")!="rattle-proof-receipt-v1" or receipt.get("status")!="checked" or
        receipt.get("executable_verified") is not False or (out/"FAILED.json").exists()):raise ValueError("not a checked MIR receipt")
    raw=(out/"source.rt").read_bytes();code,proof=parse(raw)
    for name,data,key in (("source.rt",raw,"source_sha256"),("program.rt",code,"program_sha256"),("Lib.antt",proof,"proof_sha256")):
        if sha(data)!=receipt.get(key) or filehash(out/name)!=sha(data):raise ValueError("source/proof mismatch: "+name)
    stages=receipt.get("stages")
    if not isinstance(stages,list) or len(stages)!=2:raise ValueError("missing stages")
    for stage,name in zip(stages,("theorem","typing")):
        if stage.get("step")!=name or stage.get("exit")!=0 or filehash(out/("program."+name))!=stage.get("artifact_sha256"):raise ValueError("artifact mismatch: "+name)
    print("receipt integrity matches; this does not re-run the proof checker or authenticate the producer")
    return 0
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("check");q.add_argument("source",type=P);q.add_argument("--profile",type=P,required=True);q.add_argument("--out",type=P,required=True);q.add_argument("--crate",required=True);q.add_argument("--timeout",type=int,default=60)
    q=sub.add_parser("pin-profile",help="local trusted profile: print exact detected pin JSON, no checks run");q.add_argument("profile",type=P)
    q=sub.add_parser("verify-receipt",help="check local artifact integrity, not a new proof");q.add_argument("out",type=P)
    a=p.parse_args()
    try:
        if a.mode=="verify-receipt":return verify_receipt(a.out)
        if a.mode=="pin-profile":
            d,entries=load_profile(a.profile)
            d["pins"]=actual_pins(entries);print(json.dumps(d,indent=2,sort_keys=True));return 0
        if not 1<=a.timeout<=600:raise ValueError("timeout must be 1..600 seconds")
        return run(a.source.resolve(strict=True),a.profile.resolve(strict=True),a.out.absolute(),a.crate,a.timeout)
    except (ValueError,OSError,UnicodeError,KeyError,TypeError) as e:
        print("rattle-proof: "+str(e),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
