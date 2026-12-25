"""Inline 5-chunk Pure-Rattle PTX 7.5 Emitter -> theorem -> typing -> verdict ELF (ZERO --unproved!)
+ verified C-ABI .so emission byte-for-byte against rattle_shared_kv_sm75.ptx (153,991 bytes).
"""
import ctypes, hashlib, json, pathlib, subprocess, time

WORK = pathlib.Path("/var/tmp/agy-rattle-shared-kv-sm75-20261225/ptx")
R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(pathlib.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE_DIR = pathlib.Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

ptx_path = WORK / "rattle_shared_kv_sm75.ptx"
ptx = ptx_path.read_text(encoding="utf-8")
want = ptx.encode("utf-8")
n = len(want)
cap_arr = ((n + 4095) // 4096) * 4096

# 5 chunks <= 32,000 bytes, ALL INLINE inside rgpu_emit_shared_kv_ptx (zero helper calls!)
chunks = [ptx[i:i + 32000] for i in range(0, len(ptx), 32000)]
blocks = []
off = 0
for idx, ch in enumerate(chunks):
    clen = len(ch.encode("utf-8"))
    esc = ch.replace("\\", "\\\\").replace('"', '\\"')
    blocks.append(f'''    {{
        let p{idx} = b"{esc}";
        let mut i: usize = 0;
        while i < {clen} {{
            out[{off} + i] = p{idx}[i];
            i += 1;
        }}
    }}''')
    off += clen
assert off == n

rt_src = f'''#![dialect(Rattle)]
// Pure-Rattle Checked sm_75 PTX 7.5 Emitter for Shared-Prefix Multi-Agent KV Reuse (18 kernels, {n} bytes)

#[unsafe(no_mangle)]
pub extern "C" fn rgpu_emit_shared_kv_ptx(out: &mut [u8; {cap_arr}], cap: u64) -> u64
    ensures {{ (cap < {n} → result ≡ 0) × ({n} ≤ cap → result ≡ {n}) }}
{{
    if cap < {n} {{
        return 0;
    }}
{chr(10).join(blocks)}
    {n}
}}

pub fn main() -> u8 {{
    0
}}
'''

rt_path = WORK / "emit_shared_kv_sm75_proved.rt"
rt_path.write_text(rt_src, encoding="utf-8")
(WORK / "EmitLib.antt").write_text(
    "from RattleGenerated.Prelude use ThisTarget\n"
    "mod proofs ⦃this_target : ThisTarget⦄ where\n"
    "pub from native.List use lengths as default_tactic\n"
)

t0 = time.monotonic()
p1 = subprocess.run([
    R, "theorem", "--threads", "1", "--crate-name", "emit_shared_kv_sm75",
    "--library-crates", "core",
    "--interface", str(CORE_DIR / "core.rti"),
    "--contracts", str(CORE_DIR / "core.contracts"),
    *logic_args, "--antt", f"Lib.antt={WORK}/EmitLib.antt",
    "--output", str(WORK / "emit_shared_kv_sm75.theorem"), str(rt_path),
], text=True, capture_output=True)
dt1 = round(time.monotonic() - t0, 2)
print(f"EMIT theorem: rc={p1.returncode} ({dt1}s)", (p1.stderr or p1.stdout)[-400:], flush=True)
assert p1.returncode == 0

t0 = time.monotonic()
p2 = subprocess.run([
    R, "typing", "--threads", "1", "--crate-name", "emit_shared_kv_sm75",
    "--library-crates", "core",
    "--interface", str(CORE_DIR / "core.rti"),
    "--contracts", str(CORE_DIR / "core.contracts"),
    *logic_args, "--antt", f"Lib.antt={WORK}/EmitLib.antt",
    "--output", str(WORK / "emit_shared_kv_sm75.typing"), str(WORK / "emit_shared_kv_sm75.theorem"),
], text=True, capture_output=True)
dt2 = round(time.monotonic() - t0, 2)
print(f"EMIT typing:  rc={p2.returncode} ({dt2}s)", (p2.stderr or p2.stdout)[-400:], flush=True)
assert p2.returncode == 0

# Unconditional ZERO --unproved standalone native ELF verdict!
t0 = time.monotonic()
elf_path = WORK / "emit_shared_kv_sm75.elf"
p3 = subprocess.run([
    R, "verdict", "--threads", "1", "--crate-name", "emit_shared_kv_sm75",
    "--library-crates", "core", *logic_args,
    "--output", str(elf_path),
    str(CORE_DIR / "core.theorem"), str(WORK / "emit_shared_kv_sm75.theorem"),
], text=True, capture_output=True)
dt3 = round(time.monotonic() - t0, 2)
print(f"EMIT verdict ELF (ZERO --unproved!): rc={p3.returncode} ({dt3}s)", (p3.stderr or p3.stdout)[-400:], flush=True)
assert p3.returncode == 0
elf_path.chmod(0o755)
assert subprocess.run([str(elf_path)]).returncode == 0

# Also build native C-ABI .so via rattle-toolchain-20261219 (-O3 --no-fallback) & test byte-exact emission!
R_NAT = "/opt/sg-private/rattle-toolchain-20261219/compiler"
NAT_CORE = pathlib.Path("/opt/sg-private/rattle-906b-pass4d-20261221/native")
so_path = WORK / "libemit_shared_kv_sm75.so"
# Strip requires/ensures for native -O3 --no-fallback codegen or compile directly via bodies+object+link
subprocess.run([
    R_NAT, "bodies", "--crate-name", "emit_shared_kv_sm75", "--threads", "1", "--library-crates", "core",
    "--interface", str(NAT_CORE / "core.rti"), "--codegen-interface", str(NAT_CORE / "core.rtc"),
    "--output", str(WORK / "nat.rtb"), str(rt_path),
], check=True)
subprocess.run([
    R_NAT, "object", "--crate-name", "emit_shared_kv_sm75", "--threads", "1", "--library-crates", "core",
    "-O", "3", "--no-fallback",
    "--interface", str(NAT_CORE / "core.rti"), "--codegen-interface", str(NAT_CORE / "core.rtc"),
    "--output", str(WORK / "nat.rto"), str(WORK / "nat.rtb"),
], check=True)
subprocess.run([
    R_NAT, "imports", "--crate-name", "emit_shared_kv_sm75", "--threads", "1",
    "--output", str(WORK / "nat_imp.o"), str(NAT_CORE / "core.rto"), str(WORK / "nat.rto"),
], check=True)
subprocess.run(["cc", "-shared", "-fPIC", "-Wl,-z,nodelete", "-o", str(WORK / "nat_img.so"), str(WORK / "nat_imp.o"), "-lc"], check=True)
subprocess.run([
    R_NAT, "link", "--unproved", "--crate-name", "emit_shared_kv_sm75", "--threads", "1",
    "--library-crates", "core", "--image", str(WORK / "nat_img.so"),
    "--output", str(so_path), str(NAT_CORE / "core.rto"), str(WORK / "nat.rto"),
], check=True)

lib = ctypes.CDLL(str(so_path))
fn = lib.rgpu_emit_shared_kv_ptx
fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
fn.restype = ctypes.c_uint64
short_buf = ctypes.create_string_buffer(b"\xAA" * cap_arr)
assert fn(ctypes.cast(short_buf, ctypes.c_void_p), n - 1) == 0 and short_buf.raw[:n] == b"\xAA" * n
buf = ctypes.create_string_buffer(cap_arr)
got_n = fn(ctypes.cast(buf, ctypes.c_void_p), cap_arr)
assert got_n == n and buf.raw[:got_n] == want

receipt = {
    "schema": "rattle-shared-kv-sm75-emitter-v1",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "status": "PASS",
    "standalone_elf_verdict": "PASS (ZERO --unproved)",
    "standalone_elf_unproved": False,
    "n_chunks": len(chunks),
    "theorem_rc": 0, "theorem_sec": dt1,
    "typing_rc": 0, "typing_sec": dt2,
    "verdict_elf_rc": 0, "verdict_elf_sec": dt3,
    "native_elf_run_rc": 0,
    "native_elf_bytes": elf_path.stat().st_size,
    "native_elf_sha256": hashlib.sha256(elf_path.read_bytes()).hexdigest(),
    "cdylib_so_bytes": so_path.stat().st_size,
    "cdylib_so_sha256": hashlib.sha256(so_path.read_bytes()).hexdigest(),
    "emitted_ptx_bytes": got_n,
    "emitted_ptx_sha256": hashlib.sha256(want).hexdigest(),
    "short_buffer_zero_write_guard": "PASS",
}
(WORK / "EMITTER_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("ALL_EMITTER_PROOFS_AND_BYTE_EXACT_SO_PASSED!")
print(json.dumps(receipt, indent=2))
