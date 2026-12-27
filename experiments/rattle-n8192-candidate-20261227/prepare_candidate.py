#!/usr/bin/env python3
"""Derive exactly one offline candidate from the pinned v2 generator.

This program extracts function definitions through AST. It never imports or runs
the original generator's top-level GPU smoke test.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "base"
OUT = ROOT / "candidate"
OUT.mkdir(exist_ok=True)
source = (BASE / "extract_softmax_v2_sass.py").read_text()
assert hashlib.sha256(source.encode()).hexdigest() == "d3d980b2dcb9ed2447564bfe75bc9edb9dd15457d9a43bf2bc0b763c5517338b"
tree = ast.parse(source)
definitions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
fn = definitions["make_fwd_blk256_v4_4096"]
changed = 0
for n in ast.walk(fn):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range":
        assert len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and n.args[0].value == 4
        n.args[0].value = 8
        changed += 1
assert changed == 5
fn.name = "make_fwd_blk256_v4_8192_candidate"
fn.body[0].value.value = "Isolated 256-thread CTA, one exact N8192 row, eight float4 per thread."
ast.fix_missing_locations(fn)
function_source = ast.unparse(fn) + "\n"
(OUT / "candidate_generator.py").write_text(function_source)
namespace = {}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "isolated_candidate_generator", "exec"), namespace)
entry = "rattle_softmax_fwd_n8192_candidate"
ptx = namespace[fn.name](entry)
(OUT / "candidate.ptx").write_text(ptx)

assembly_fn = ast.get_source_segment(source, definitions["assemble_one"])
assert assembly_fn.count("tsz <= 6400") == 1
assembly_fn = assembly_fn.replace("tsz <= 6400", "0 < tsz <= 16384 and tsz % 16 == 0")
assembly_fn = assembly_fn.replace("    cub = p_cub.read_bytes()", "    (WORK / f'{name}.sass').write_text(dis)\n    (WORK / 'ptxas.log').write_text(ptxas_log + '\\n')\n    cub = p_cub.read_bytes()")
assembly_script = '''#!/usr/bin/env python3
"""Offline CPU assembly only. No CUDA context, torch import or GPU launch."""
import hashlib, json, re, subprocess, tarfile, time, traceback
from pathlib import Path
WORK = Path(__file__).resolve().parent
''' + assembly_fn + '''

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
        assert hashlib.sha256(ptx.encode()).hexdigest() == "PTX_SHA_PLACEHOLDER"
        k = assemble_one(12,"fwd_n8192_candidate",12,"fwd",256,1,
            "rattle_softmax_fwd_n8192_candidate",ptx)
        assert k["n_slots"] <= 1024
        assert len(k["bar_sync_slots"]) == 4
        assert k["has_ldg128"] and k["has_stg128"]
        assert k["has_mufu_ex2"] and k["has_mufu_rcp"]
        (WORK / "candidate_specs.json").write_text(json.dumps(k,indent=2)+"\\n")
        receipt.update({"ok":True,"n_slots":k["n_slots"],"text_bytes":k["text_bytes"],
            "text_sha256":k["text_sha256"],"cubin_sha256":k["cubin_sha256"],
            "bar_sync_slots":k["bar_sync_slots"],"ptxas_info":k["ptxas_info"]})
    except Exception:
        failed = True
        receipt.update({"ok":False,"error":traceback.format_exc()})
    receipt["finished_unix"] = time.time()
    (WORK / "assembly_receipt.json").write_text(json.dumps(receipt,indent=2)+"\\n")
    with tarfile.open(WORK / "assembly_output.tar.gz","w:gz") as tf:
        for name in ["assembly_receipt.json","candidate_specs.json","fwd_n8192_candidate.cubin","fwd_n8192_candidate.sass","ptxas.log"]:
            p = WORK / name
            if p.is_file(): tf.add(p,arcname=name)
    print(json.dumps(receipt),flush=True)
    if failed: raise SystemExit(1)

if __name__ == "__main__": main()
'''
assembly_script = assembly_script.replace("PTX_SHA_PLACEHOLDER",hashlib.sha256(ptx.encode()).hexdigest())
(OUT / "assemble_candidate.py").write_text(assembly_script)
cols = [t * 1024 + tid * 4 + k for t in range(8) for tid in range(256) for k in range(4)]
assert sorted(cols) == list(range(8192))
assert all((t * 1024 + tid * 4) * 4 % 16 == 0 for t in range(8) for tid in range(256))
receipt = {
    "schema":"n8192-source-derivation-v1", "source_generator_sha256":hashlib.sha256(source.encode()).hexdigest(),
    "changed_range_loops":changed,"definition_only_ast_extraction":True,"gpu_execution":False,
    "entry":entry,"candidate_count":1,"n":8192,"threads":256,"float4_vectors_per_thread":8,
    "coverage": {"count":len(cols),"unique":len(set(cols)),"minimum":min(cols),"maximum":max(cols),"exact_permutation_of_row":True,"float4_byte_offsets_aligned":True},
    "required_admission":{"n":8192,"causal":0,"input_and_output_alignment_bytes":16,"contiguous":True,"batch_min":1,"batch_max":128,"nonaliasing":True,"logits":"finite FP32 within [-80,80], or negative infinity","upstream_abs_max":16},
    "files":{p.name:{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.iterdir()) if p.is_file()}
}
(OUT / "source_derivation.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))
