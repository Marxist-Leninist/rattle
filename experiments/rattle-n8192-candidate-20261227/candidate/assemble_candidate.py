#!/usr/bin/env python3
"""Offline CPU assembly only. No CUDA context, torch import or GPU launch."""
import hashlib, json, re, subprocess, tarfile, time, traceback
from pathlib import Path
WORK = Path(__file__).resolve().parent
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
    (WORK / f'{name}.sass').write_text(dis)
    (WORK / 'ptxas.log').write_text(ptxas_log + '\n')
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
    receipt = {"schema":"n8192-offline-assembly-v1", "gpu_execution":False,
        "candidate_count":1, "toolchain":{}, "started_unix":time.time()}
    expected = {
        "/usr/local/cuda/bin/ptxas":"19e72e997567f783361f2b27403689d4254cde5d6ee78757660217126cd1a0e7",
        "/usr/local/cuda/bin/nvdisasm":"6df0054fac801e7ab7d251506cfe52a1171c207de0923d8a3d57fdd5a1f6d982"}
    failed = False
    try:
        for path, digest in expected.items():
            actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            assert actual == digest, (path,actual)
            receipt["toolchain"][path] = {"sha256":actual,
                "version":subprocess.check_output([path,"--version"],text=True)}
        ptx = (WORK / "candidate.ptx").read_text()
        assert hashlib.sha256(ptx.encode()).hexdigest() == "87743b660ada2100607680f465eb56e26df232dee289e678cda4619191776d62"
        k = assemble_one(12,"fwd_n8192_candidate",12,"fwd",256,1,
            "rattle_softmax_fwd_n8192_candidate",ptx)
        assert k["n_slots"] <= 1024
        assert len(k["bar_sync_slots"]) == 4
        assert k["has_ldg128"] and k["has_stg128"]
        assert k["has_mufu_ex2"] and k["has_mufu_rcp"]
        (WORK / "candidate_specs.json").write_text(json.dumps(k,indent=2)+"\n")
        receipt.update({"ok":True,"n_slots":k["n_slots"],"text_bytes":k["text_bytes"],
            "text_sha256":k["text_sha256"],"cubin_sha256":k["cubin_sha256"],
            "bar_sync_slots":k["bar_sync_slots"],"ptxas_info":k["ptxas_info"]})
    except Exception:
        failed = True
        receipt.update({"ok":False,"error":traceback.format_exc()})
    receipt["finished_unix"] = time.time()
    (WORK / "assembly_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    with tarfile.open(WORK / "assembly_output.tar.gz","w:gz") as tf:
        for name in ["assembly_receipt.json","candidate_specs.json","fwd_n8192_candidate.cubin","fwd_n8192_candidate.sass","ptxas.log"]:
            p = WORK / name
            if p.is_file(): tf.add(p,arcname=name)
    print(json.dumps(receipt),flush=True)
    if failed: raise SystemExit(1)

if __name__ == "__main__": main()
