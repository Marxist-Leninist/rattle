import ctypes as C
import hashlib
import json
import platform
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RATTLE = Path("/var/tmp/dot-rattle-factor-pairrows.6TJdz5bH/librattle_factor.so")
RATTLE_SHA = "917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321"
P = C.POINTER(C.c_float)
F = np.float32
ptr = lambda x: x.ctypes.data_as(P)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(RATTLE) == RATTLE_SHA
assert sha(HERE / "factor_reference.rt") == (HERE / "reference.sha256").read_text().strip()

def load(path, symbol):
    fun = getattr(C.CDLL(str(path)), symbol)
    fun.argtypes = [P] * 6 + [C.c_uint64] * 2 + [C.c_float] * 7
    fun.restype = C.c_uint64
    return fun

rattle = load(RATTLE, "factor_update")
control = load(HERE / "libc_factor_pairrows.so", "factor_c_pairrows")
shapes = [(1,1),(2,3),(7,13),(31,17),(63,65),(255,257),(256,256),(257,255)]
steps = 8
seeds = [70,71,72]
case_count = 0
words = 0
updated = 0
digest = hashlib.sha256()
for nr,nc in shapes:
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p = rng.normal(0,.03,(nr,nc)).astype(F)
        m = rng.normal(0,.01,(nr,nc)).astype(F)
        row = rng.uniform(0,.003,nr).astype(F)
        col = rng.uniform(0,.003,nc).astype(F)
        if seed == 70:
            m.fill(0); row.fill(0); col.fill(0)
        initial = [p,m,row,col,np.zeros(nc,F)]
        states = [[x.copy() for x in initial] for _ in range(2)]
        for t in range(1,steps+1):
            if seed == 70 and t == 1:
                g = np.zeros((nr,nc),F)
            elif seed == 72 and t % 2 == 1:
                g = rng.normal(0,1e-18,(nr,nc)).astype(F)
            else:
                g = rng.normal(0,.1,(nr,nc)).astype(F)
            sc = [float(F(x)) for x in (.003,.01,.9,.999,1-.9**t,1-.999**t,1e-8)]
            grad_before = g.view(np.uint32).copy()
            for fun,state in zip((rattle,control),states):
                assert fun(ptr(state[0]),ptr(g),*[ptr(x) for x in state[1:]],nr,nc,*sc) == nr*nc
                assert np.array_equal(g.view(np.uint32),grad_before)
            for a,b in zip(*states):
                assert np.array_equal(a.view(np.uint32),b.view(np.uint32)), (nr,nc,seed,t)
                assert np.isfinite(a).all()
                words += a.size
                digest.update(a.tobytes())
            updated += nr*nc
        case_count += 1

# Invalid-input parity: both functions reject before modifying any supplied storage.
a = np.ones((4,4),F)
arrs = [a,a.copy(),np.zeros_like(a),np.zeros(4,F),np.zeros(4,F),np.zeros(4,F)]
args = [ptr(x) for x in arrs]
good = [.003,.01,.9,.999,.1,.001,1e-8]
bad = []
for nr,nc in [(0,4),(4,0),(65536,4),(4,65536),(65535,65535)]:
    bad.append((args,nr,nc,good))
for pos,value in [(0,-1),(1,-1),(2,-1),(2,1),(3,-1),(3,1),(4,0),(5,0),(6,0),(0,float("nan"))]:
    sc = good.copy(); sc[pos] = value
    bad.append((args,4,4,sc))
for ix in range(6):
    aa = args.copy(); aa[ix] = None
    bad.append((aa,4,4,good))
for i in range(6):
    for j in range(i+1,6):
        aa = args.copy(); aa[j] = aa[i]
        bad.append((aa,4,4,good))
for ix in range(6):
    aa = args.copy()
    aa[ix] = C.cast(C.c_void_p(C.cast(args[ix],C.c_void_p).value + 1), P)
    bad.append((aa,4,4,good))
before = [x.tobytes() for x in arrs]
for aa,nr,nc,sc in bad:
    for fun in (rattle,control):
        assert fun(*aa,nr,nc,*sc) == 0
        assert before == [x.tobytes() for x in arrs]

result = {
    "status": "pass",
    "comparison": "C paired-row control vs pinned Rattle paired-row native factor",
    "shapes": shapes, "seeds": seeds, "steps_each": steps,
    "state_sequences": case_count, "native_update_pairs": case_count*steps,
    "exact_state_words": words, "updated_elements": updated,
    "gradient_immutability": True, "invalid_cases_rejected_by_each": len(bad),
    "invalid_calls_left_storage_unchanged": True,
    "state_digest": digest.hexdigest(),
    "rattle_binary_sha256": sha(RATTLE),
    "c_binary_sha256": sha(HERE / "libc_factor_pairrows.so"),
    "c_source_sha256": sha(HERE / "factor_pairrows.c"),
    "rattle_source_sha256": sha(HERE / "factor_reference.rt"),
    "verification_source_sha256": sha(__file__),
    "numpy": np.__version__, "platform": platform.platform(),
    "scope": "Exact native output and rejection parity; no performance tests; no whole-program proof."
}
(HERE / "verification.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
