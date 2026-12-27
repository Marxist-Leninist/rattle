#!/usr/bin/env python3
"""Offline assembly of two fixed GEMM proposals; no GPU context or launch."""
import hashlib,json,re,subprocess,tarfile,time,traceback
from pathlib import Path
WORK=Path(__file__).resolve().parent
def assemble_one(kid, name, regime, direction, block_x, rows_per_cta, entry, ptx_src):
    p_ptx = WORK / f"{name}.ptx"
    p_cub = WORK / f"{name}.cubin"
    p_ptx.write_text(ptx_src)
    r = subprocess.run(["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "-v", str(p_ptx), "-o", str(p_cub)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed on {name}:\n{r.stderr}")
    ptxas_log = (r.stdout + r.stderr).strip()
    assert "0 bytes spill stores, 0 bytes spill loads" in ptxas_log, f"Register spill in {name}!\n{ptxas_log}"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", "-hex", str(p_cub)], text=True)
    (WORK/f'{name}.sass').write_text(dis)
    (WORK/f'{name}.ptxas.log').write_text(ptxas_log+'\n')
    cub = p_cub.read_bytes()
    e_shoff = int.from_bytes(cub[40:48], "little")
    e_shent = int.from_bytes(cub[58:60], "little")
    e_shnum = int.from_bytes(cub[60:62], "little")
    e_str   = int.from_bytes(cub[62:64], "little")
    sh = cub[e_shoff + e_str * e_shent : e_shoff + (e_str + 1) * e_shent]
    shstr = cub[int.from_bytes(sh[24:32], "little") : int.from_bytes(sh[24:32], "little") + int.from_bytes(sh[32:40], "little")]
    toff = tsz = None
    for i in range(e_shnum):
        h = cub[e_shoff + i * e_shent : e_shoff + (i + 1) * e_shent]
        nm = int.from_bytes(h[0:4], "little")
        sn = shstr[nm : shstr.index(0, nm)].decode()
        if sn == f".text.{entry}":
            toff = int.from_bytes(h[24:32], "little")
            tsz  = int.from_bytes(h[32:40], "little")
            break
    assert toff is not None and 0 < tsz <= 16384 and tsz % 16 == 0, f"Bad text section {name}: off={toff}, sz={tsz}"
    text_bytes = cub[toff : toff + tsz]
    sc = bytearray(cub)
    sc[toff : toff + tsz] = bytes(tsz)
    slots = [[int.from_bytes(text_bytes[k:k+8], "little"), int.from_bytes(text_bytes[k+8:k+16], "little")] for k in range(0, tsz, 16)]
    bar_slots = []
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and "BAR.SYNC" in m.group(2):
            bar_slots.append(int(m.group(1), 16) // 16)
    return {
        "id": kid, "name": name, "regime": regime, "direction": direction,
        "block_x": block_x, "rows_per_cta": rows_per_cta, "entry": entry,
        "ptxas_info": " | ".join(l.strip() for l in ptxas_log.splitlines() if "Used" in l or "spill" in l),
        "cubin_bytes": len(cub), "cubin_sha256": hashlib.sha256(cub).hexdigest(),
        "text_offset": toff, "text_bytes": tsz, "n_slots": len(slots),
        "text_sha256": hashlib.sha256(text_bytes).hexdigest(),
        "scaffold_sha256": hashlib.sha256(sc).hexdigest(),
        "scaffold_hex": sc.hex(),
        "slots": slots,
        "bar_sync_slots": bar_slots,
        "has_shfl_bfly": "SHFL.BFLY" in dis,
        "has_mufu_ex2": "MUFU.EX2" in dis,
        "has_mufu_rcp": "MUFU.RCP" in dis,
        "has_ldg128": "LDG.E.128" in dis,
        "has_stg128": "STG.E.128" in dis,
    }
def main():
    receipt={"schema":"rattle-gemm-offline-assembly-v1","gpu_execution":False,"proposals":[128,256],"started_unix":time.time(),"toolchain":{}}
    expected={"/usr/local/cuda/bin/ptxas":"19e72e997567f783361f2b27403689d4254cde5d6ee78757660217126cd1a0e7","/usr/local/cuda/bin/nvdisasm":"6df0054fac801e7ab7d251506cfe52a1171c207de0923d8a3d57fdd5a1f6d982"}
    failed=False
    try:
        for name,digest in expected.items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
            receipt["toolchain"][name]={"sha256":digest,"version":subprocess.check_output([name,"--version"],text=True)}
        kernels=[]
        for kid,threads in enumerate([128,256]):
            source=(WORK/f"gemm{threads}.ptx").read_text()
            k=assemble_one(kid,f"gemm{threads}",kid,"gemm",threads,0,f"rattle_bgemm_b{threads}",source)
            assert "FFMA" in (WORK/f"gemm{threads}.sass").read_text() and k["bar_sync_slots"]==[]
            kernels.append(k)
        (WORK/"gemm_specs.json").write_text(json.dumps({"kernels":kernels,"total_slots":sum(k["n_slots"] for k in kernels)},indent=2)+"\n")
        receipt.update(ok=True,kernels=[{key:k[key] for key in ["id","name","n_slots","text_bytes","text_sha256","cubin_sha256","ptxas_info"]} for k in kernels])
    except Exception:
        failed=True;receipt.update(ok=False,error=traceback.format_exc())
    receipt["finished_unix"]=time.time()
    (WORK/"assembly_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    with tarfile.open(WORK/"assembly_output.tar.gz","w:gz") as tf:
        for name in ["gemm_specs.json","assembly_receipt.json"]+[f"gemm{t}.{s}" for t in [128,256] for s in ["cubin","sass","ptxas.log"]]:
            if (WORK/name).is_file():tf.add(WORK/name,arcname=name)
    print(json.dumps(receipt),flush=True)
    if failed:raise SystemExit(1)
if __name__=="__main__":main()
