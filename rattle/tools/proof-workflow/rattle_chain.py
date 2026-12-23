#!/usr/bin/env python3
"""Check a small, ordered Rattle source+proof crate chain using the real compiler."""
import argparse, json, pathlib, subprocess, time, sys
import rattle_proof as rp
P=pathlib.Path
SCHEMA="rattle-proof-chain-v1"
RESERVED={"core","std","os","access","alloc","heap","global"}
STAGES=("interface","contracts","theorem","typing")
SIDECARS=("below","layouts","records")

def sidecar_pins(e):
    result={}
    for suffix in SIDECARS:
        f=P(str(e["contracts"])+"."+suffix)
        if f.is_symlink() or not f.is_file():raise ValueError("missing core contracts sidecar: "+suffix)
        result[suffix]=rp.filehash(f)
    return result

def manifest(path):
    raw=path.read_bytes()
    if len(raw)>65536:raise ValueError("manifest too large")
    d=json.loads(raw)
    if set(d)!={"schema","crates"} or d["schema"]!=SCHEMA or not isinstance(d["crates"],list) or not 2<=len(d["crates"])<=8:raise ValueError("invalid manifest")
    seen=set(); prepared=[]
    for row in d["crates"]:
        if not isinstance(row,dict) or set(row)!={"name","source"}:raise ValueError("invalid crate row")
        name,src=row["name"],row["source"]
        if not isinstance(name,str) or not rp.IDENT.fullmatch(name) or name in RESERVED or name in seen:raise ValueError("duplicate/invalid crate name")
        if not isinstance(src,str) or P(src).name!=src or not src.endswith(".rt"):raise ValueError("source must be a local .rt basename")
        p=path.parent/src
        if p.is_symlink() or not p.is_file():raise ValueError("source is not a regular file")
        source=p.read_bytes(); code,proof=rp.parse(source)
        seen.add(name); prepared.append((name,source,code,proof))
    return raw,prepared

def check_hashes(out,expected):
    for rel,digest in expected.items():
        f=out/rel
        if f.is_symlink() or not f.is_file() or rp.filehash(f)!=digest:raise ValueError("snapshot or artifact changed: "+rel)

def verify(out):
    receipt=json.loads((out/"CHAIN-CHECKED.json").read_text())
    if receipt.get("schema")!="rattle-proof-chain-receipt-v1" or receipt.get("executable_verified") is not False or receipt.get("status")!="checked" or (out/"FAILED.json").exists():raise ValueError("not a checked chain")
    names=receipt["crates"]
    if not isinstance(names,list) or not 2<=len(names)<=8 or len(set(names))!=len(names) or any(not isinstance(n,str) or not rp.IDENT.fullmatch(n) or n in RESERVED for n in names):raise ValueError("invalid receipt crate names")
    expected={"manifest.json"}
    steps=[]
    for i,n in enumerate(names):
        expected.update(n+"/"+s for s in ("source.rt","program.rt","Lib.antt"))
        use=STAGES if i<len(names)-1 else STAGES[2:]
        expected.update(n+"."+s for s in use)
        if i<len(names)-1:expected.update(n+".contracts."+s for s in SIDECARS)
        steps.extend((n,s) for s in use)
    if set(receipt["hashes"])!=expected or [(x["crate"],x["step"]) for x in receipt["stages"]]!=steps or any(x["exit"]!=0 for x in receipt["stages"]):raise ValueError("incomplete receipt")
    check_hashes(out,receipt["hashes"])
    for n in names:
        code,proof=rp.parse((out/n/"source.rt").read_bytes())
        if code!=(out/n/"program.rt").read_bytes() or proof!=(out/n/"Lib.antt").read_bytes():raise ValueError("source/proof mismatch")
    rows=json.loads((out/"manifest.json").read_bytes())["crates"]
    if [x["name"] for x in rows]!=names:raise ValueError("manifest order mismatch")
    print("chain receipt integrity matches; this is not a full executable verdict or publisher authentication")

def check(path,profile,sidecars,out,timeout):
    raw,prepared=manifest(path)
    p,e=rp.load_profile(profile)
    pins=rp.actual_pins(e)
    if pins!=p["pins"]:raise ValueError("toolchain/dependency pin mismatch")
    core_pins=sidecar_pins(e)
    if json.loads(sidecars.read_text())!=core_pins:raise ValueError("core contracts sidecar pin mismatch")
    out.mkdir(mode=0o700,exist_ok=False)
    hashes={}; stages=[]
    def add(rel,data):
        f=out/rel
        with f.open("xb") as file:file.write(data)
        hashes[rel]=rp.sha(data)
    add("manifest.json",raw)
    for n,source,code,proof in prepared:
        (out/n).mkdir(mode=0o700)
        add(n+"/source.rt",source);add(n+"/program.rt",code);add(n+"/Lib.antt",proof)
    common=["--threads","1","--library-crates","core"]
    interface=["--interface",str(e["interface"])]
    contracts=["--contracts",str(e["contracts"])]
    logic=["--checked-logic",str(e["checked_logic"]),"--logic-hashes",str(e["logic_hashes"])]
    for n,f in p["logic"]:logic+=["--logic",n+"="+f]
    receipt={"schema":"rattle-proof-chain-receipt-v1","crates":[n for n,*_ in prepared],"toolchain_pins":pins,"core_contract_sidecars":core_pins,"hashes":hashes,"stages":stages,"executable_verified":False,"scope":"ordered application crates: interface/contracts/theorem/MIR typing against pinned core contracts"}
    def run(n,step,args,inp):
        check_hashes(out,hashes)
        rel=n+"."+step; dst=out/rel; start=time.monotonic()
        with (out/(n+"-"+step+".log")).open("xb") as f:
            v=subprocess.run([str(e["compiler"]),step,"--output",str(dst),"--crate-name",n,*common,*args,str(inp)],cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        stages.append({"crate":n,"step":step,"exit":v.returncode,"seconds":time.monotonic()-start})
        if v.returncode or not dst.is_file() or dst.is_symlink() or dst.stat().st_size==0:raise RuntimeError(n+" "+step+" did not produce a checked artifact")
        check_hashes(out,hashes); hashes[rel]=rp.filehash(dst)
        if step=="contracts":
            for suffix in SIDECARS:
                f=P(str(dst)+"."+suffix)
                if f.is_symlink() or not f.is_file():raise RuntimeError("missing contracts sidecar")
                hashes[rel+"."+suffix]=rp.filehash(f)
        return str(dst)
    try:
        for i,(n,*_) in enumerate(prepared):
            src=out/n/"program.rt"; proof=["--antt","Lib.antt="+str(out/n/"Lib.antt")]
            shared=i<len(prepared)-1
            if shared:
                inf=run(n,"interface",interface,src)
                con=run(n,"contracts",interface+contracts+logic,src)
                own=["--contracts",con]
            else:own=[]
            th=run(n,"theorem",interface+contracts+logic+own+proof,src)
            run(n,"typing",interface+contracts+logic+own+proof,th)
            if shared:
                interface+=["--interface",inf]; contracts+=["--contracts",con]
        if rp.actual_pins(e)!=pins or sidecar_pins(e)!=core_pins:raise RuntimeError("toolchain changed during check")
        check_hashes(out,hashes)
        receipt["status"]="checked";rp.atomic_json(out/"CHAIN-CHECKED.json",receipt)
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as ex:
        receipt["status"]="failed";receipt["error"]=str(ex);rp.atomic_json(out/"FAILED.json",receipt)
        raise
    verify(out)

def main():
    a=argparse.ArgumentParser(description=__doc__); sub=a.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("check");c.add_argument("manifest",type=P);c.add_argument("--profile",type=P,required=True);c.add_argument("--core-sidecar-pins",type=P,required=True);c.add_argument("--out",type=P,required=True);c.add_argument("--timeout",type=int,default=90)
    k=sub.add_parser("pin-core-sidecars");k.add_argument("profile",type=P)
    v=sub.add_parser("verify-receipt");v.add_argument("out",type=P)
    args=a.parse_args()
    try:
        if args.cmd=="verify-receipt":verify(args.out)
        elif args.cmd=="pin-core-sidecars":
            _,e=rp.load_profile(args.profile);print(json.dumps(sidecar_pins(e),sort_keys=True))
        else:
            if not 1<=args.timeout<=600:raise ValueError("invalid timeout")
            check(args.manifest.resolve(strict=True),args.profile.resolve(strict=True),args.core_sidecar_pins.resolve(strict=True),args.out.absolute(),args.timeout)
        return 0
    except (KeyError,TypeError,ValueError,OSError,RuntimeError,subprocess.TimeoutExpired) as ex:
        print("rattle-chain: "+str(ex),file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
