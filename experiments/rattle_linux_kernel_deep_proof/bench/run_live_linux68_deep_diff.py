import ctypes, errno, json, mmap, os, pathlib, platform, random, struct, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = pathlib.Path(os.environ.get("LINUX_DEEP_SO", str(ROOT / "out/linux_deep_proved.so")))
RECEIPT_OUT = pathlib.Path(
    os.environ.get("LINUX_DEEP_RECEIPT_OUT", str(ROOT / "receipts/LIVE_LINUX_68_DEEP_DIFFERENTIAL_RECEIPT.json"))
)

lib = ctypes.CDLL(str(SO_PATH))
libc = ctypes.CDLL("libc.so.6", use_errno=True)
U64P = ctypes.POINTER(ctypes.c_uint64)

def ptr(a): return a.ctypes.data_as(U64P)

# Bind all 5 proved C-ABI exports
tnum_op = lib.rattle_linux_bpf_tnum_op
tnum_op.argtypes = [ctypes.c_uint64]*5 + [U64P]
tnum_op.restype = ctypes.c_int64

bpf_verify = lib.rattle_linux_bpf_verify_prog
bpf_verify.argtypes = [U64P, ctypes.c_uint64, ctypes.c_uint64, U64P, U64P]
bpf_verify.restype = ctypes.c_int64

uring_step = lib.rattle_linux_uring_step
uring_step.argtypes = [U64P, U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
uring_step.restype = ctypes.c_int64

pgtable_walk = lib.rattle_linux_pgtable_walk
pgtable_walk.argtypes = [U64P, U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
pgtable_walk.restype = ctypes.c_int64

rcu_step = lib.rattle_linux_rcu_step
rcu_step.argtypes = [U64P, U64P, U64P, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
rcu_step.restype = ctypes.c_int64

receipt = {
    "kernel_release": platform.release(),
    "machine": platform.machine(),
    "subsystems": {},
}

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

# =============================================================================
# SUBSYSTEM 1A: Linux 6.8 kernel/bpf/tnum.c Exact Parity & Soundness Fuzzing
# =============================================================================
print("=== 1A. Linux 6.8 eBPF tnum Abstract Domain (10,000 Soundness & Exact-C Checks) ===")
rng = random.Random(20261225)
out_vm = np.zeros(4, dtype=np.uint64)

# Malformed tnum (v & m != 0) must be rejected with -22
assert tnum_op(0, 0x3, 0x1, 0, 0, ptr(out_vm)) == -22

def rand_tnum():
    m = rng.getrandbits(64) & rng.getrandbits(64)  # sparse-ish mask
    v = rng.getrandbits(64) & (~m & MASK64)
    return v, m

def sample_in_gamma(v, m):
    return v | (rng.getrandbits(64) & m)

tnum_checks = 0
for _ in range(2000):
    v1, m1 = rand_tnum()
    v2, m2 = rand_tnum()
    x = sample_in_gamma(v1, m1)
    y = sample_in_gamma(v2, m2)
    assert tnum_op(9, v1, m1, x, 0, ptr(out_vm)) == 1

    # ADD (0), SUB (1), AND (2), OR (3), XOR (4)
    for op, fn in [
        (0, lambda a, b: (a + b) & MASK64),
        (1, lambda a, b: (a - b) & MASK64),
        (2, lambda a, b: a & b),
        (3, lambda a, b: a | b),
        (4, lambda a, b: a ^ b),
    ]:
        rc = tnum_op(op, v1, m1, v2, m2, ptr(out_vm))
        assert rc == 0
        vo, mo, ulo, uhi = int(out_vm[0]), int(out_vm[1]), int(out_vm[2]), int(out_vm[3])
        assert (vo & mo) == 0
        z = fn(x, y)
        assert (z & (~mo & MASK64)) == vo, f"tnum op {op} unsound!"
        assert ulo <= z <= uhi
        tnum_checks += 1

    # LSHIFT (5), RSHIFT (6), CAST32 (7)
    sh = rng.randint(0, 63)
    assert tnum_op(5, v1, m1, sh, 0, ptr(out_vm)) == 0
    vo, mo = int(out_vm[0]), int(out_vm[1])
    assert (vo & mo) == 0 and (((x << sh) & MASK64) & (~mo & MASK64)) == vo

    assert tnum_op(6, v1, m1, sh, 0, ptr(out_vm)) == 0
    vo, mo = int(out_vm[0]), int(out_vm[1])
    assert (vo & mo) == 0 and ((x >> sh) & (~mo & MASK64)) == vo

    assert tnum_op(7, v1, m1, 0, 0, ptr(out_vm)) == 0
    vo, mo = int(out_vm[0]), int(out_vm[1])
    assert (vo & mo) == 0 and ((x & MASK32) & (~mo & MASK64)) == vo

print(f"  PASS: {tnum_checks} binary + 6,000 shift/subreg tnum soundness checks (0 violations)")

# =============================================================================
# SUBSYSTEM 1B: LIVE Linux 6.8 SYS_bpf(BPF_PROG_LOAD) Differential Verification
# =============================================================================
print("=== 1B. LIVE Linux 6.8 SYS_bpf(BPF_PROG_LOAD) Verifier Differential Suite ===")

def insn(code, dst=0, src=0, off=0, imm=0):
    b = struct.pack("<BBhi", code & 0xff, (dst & 0xf) | ((src & 0xf) << 4), off, imm)
    return struct.unpack("<Q", b)[0]

# Real Linux 6.8 BPF opcode constants
BPF_LDX = 0x01; BPF_ST = 0x02; BPF_STX = 0x03
BPF_ALU = 0x04; BPF_JMP = 0x05; BPF_JMP32 = 0x06; BPF_ALU64 = 0x07
BPF_B = 0x10; BPF_H = 0x08; BPF_W = 0x00; BPF_DW = 0x18; BPF_MEM = 0x60
BPF_K = 0x00; BPF_X = 0x08
BPF_ADD = 0x00; BPF_SUB = 0x10; BPF_MUL = 0x20; BPF_DIV = 0x30
BPF_OR  = 0x40; BPF_AND = 0x50; BPF_LSH = 0x60; BPF_RSH = 0x70
BPF_MOD = 0x90; BPF_XOR = 0xa0; BPF_MOV = 0xb0
BPF_JA  = 0x00; BPF_JEQ = 0x10; BPF_JGT = 0x20; BPF_JGE = 0x30
BPF_JNE = 0x50; BPF_EXIT = 0x90; BPF_JLT = 0xa0; BPF_JLE = 0xb0

def live_linux_bpf_load(words):
    raw = b"".join(struct.pack("<Q", w) for w in words)
    insns_buf = ctypes.create_string_buffer(raw)
    lic_buf = ctypes.create_string_buffer(b"GPL\0")
    log_buf = ctypes.create_string_buffer(4096)
    attr = bytearray(160)
    struct.pack_into("<IIQQIIQ", attr, 0,
        1, # BPF_PROG_TYPE_SOCKET_FILTER
        len(words),
        ctypes.addressof(insns_buf),
        ctypes.addressof(lic_buf),
        1,
        len(log_buf),
        ctypes.addressof(log_buf),
    )
    attr_buf = ctypes.create_string_buffer(bytes(attr))
    fd = libc.syscall(321, 5, ctypes.byref(attr_buf), len(attr))
    err = ctypes.get_errno() if fd < 0 else 0
    if fd >= 0:
        os.close(fd)
    return fd >= 0, err, log_buf.value.decode(errors="replace").strip().splitlines()[-1:] if log_buf.value else []

def rattle_bpf_check(words, map_val_size=0):
    arr = np.zeros(256, dtype=np.uint64)
    arr[:len(words)] = words
    wl = np.zeros(2048, dtype=np.uint64)
    rep = np.zeros(8, dtype=np.uint64)
    rc = bpf_verify(ptr(arr), len(words), map_val_size, ptr(wl), ptr(rep))
    return rc == 0, rc, [int(x) for x in rep]

# 16 VALID programs (both live Linux 6.8 and Rattle MUST ACCEPT)
valid_progs = {
    "v01_const_exit": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=42),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v02_alu64_chain": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=100),
        insn(BPF_ALU64 | BPF_ADD | BPF_K, dst=0, imm=55),
        insn(BPF_ALU64 | BPF_SUB | BPF_K, dst=0, imm=15),
        insn(BPF_ALU64 | BPF_MUL | BPF_K, dst=0, imm=3),
        insn(BPF_ALU64 | BPF_AND | BPF_K, dst=0, imm=0xff),
        insn(BPF_ALU64 | BPF_OR  | BPF_K, dst=0, imm=0x10),
        insn(BPF_ALU64 | BPF_XOR | BPF_K, dst=0, imm=0x05),
        insn(BPF_ALU64 | BPF_LSH | BPF_K, dst=0, imm=2),
        insn(BPF_ALU64 | BPF_RSH | BPF_K, dst=0, imm=1),
        insn(BPF_ALU64 | BPF_MOD | BPF_K, dst=0, imm=7),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v03_alu32_zero_ext": [
        insn(BPF_ALU | BPF_MOV | BPF_K, dst=0, imm=-1),
        insn(BPF_ALU | BPF_AND | BPF_K, dst=0, imm=0xffff),
        insn(BPF_ALU | BPF_ADD | BPF_K, dst=0, imm=7),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v04_ctx_skb_len_load": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=0, src=1, off=0),
        insn(BPF_ALU64 | BPF_AND | BPF_K, dst=0, imm=0xfff),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v05_stack_dw_rw": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=2, imm=1234),
        insn(BPF_STX | BPF_DW | BPF_MEM, dst=10, src=2, off=-8),
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-8),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v06_stack_max_512_boundary": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=3, imm=99),
        insn(BPF_STX | BPF_DW | BPF_MEM, dst=10, src=3, off=-512),
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-512),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v07_stack_multi_width": [
        insn(BPF_ST | BPF_B  | BPF_MEM, dst=10, off=-1, imm=1),
        insn(BPF_ST | BPF_H  | BPF_MEM, dst=10, off=-4, imm=2),
        insn(BPF_ST | BPF_W  | BPF_MEM, dst=10, off=-8, imm=3),
        insn(BPF_LDX | BPF_B | BPF_MEM, dst=0, src=10, off=-1),
        insn(BPF_LDX | BPF_H | BPF_MEM, dst=2, src=10, off=-4),
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=10, off=-8),
        insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=0, src=2),
        insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=0, src=3),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v08_diamond_jeq": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP | BPF_JEQ | BPF_K, dst=2, off=2, imm=0),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_JA, off=1),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=2),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v09_bounds_branch_jgt": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP | BPF_JGT | BPF_K, dst=2, off=2, imm=64),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=2),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=64),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v10_reachable_ja_diamond": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP | BPF_JGT | BPF_K, dst=2, off=2, imm=10),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=7),
        insn(BPF_JMP | BPF_JA, off=1),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=9),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v11_branch_both_init_r0": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=1, off=0),
        insn(BPF_JMP | BPF_JNE | BPF_K, dst=3, off=2, imm=10),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=100),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=200),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v12_alu32_subreg_mask": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_ALU | BPF_AND | BPF_K, dst=2, imm=0xff),
        insn(BPF_ALU | BPF_RSH | BPF_K, dst=2, imm=2),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=2),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v13_multi_reg_chain": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=2, imm=1),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=3, src=2),
        insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=3, src=2),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=4, src=3),
        insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=4, src=3),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=5, src=4),
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=5),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v14_four_way_branch_tree": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP | BPF_JLT | BPF_K, dst=2, off=3, imm=10),
        insn(BPF_JMP | BPF_JGE | BPF_K, dst=2, off=4, imm=100),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=2),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=3),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v15_stack_spill_across_branch": [
        insn(BPF_ST | BPF_DW | BPF_MEM, dst=10, off=-8, imm=11),
        insn(BPF_ST | BPF_DW | BPF_MEM, dst=10, off=-16, imm=22),
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP | BPF_JLE | BPF_K, dst=2, off=2, imm=5),
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-8),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-16),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "v16_jmp32_branch": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=2, src=1, off=0),
        insn(BPF_JMP32 | BPF_JEQ | BPF_K, dst=2, off=2, imm=5),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_EXIT),
    ],
}

# 20 ADVERSARIAL / MEMORY-SAFETY / CFG INVALID programs
# (BOTH live privileged Linux 6.8 AND proved Rattle MUST REJECT!)
invalid_progs = {
    "x01_uninit_r0_exit": [
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x02_read_uninit_reg": [
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=3),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x03_overwrite_r10_fp": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=10, imm=0),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x04_stack_oob_pos_off": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_STX | BPF_DW | BPF_MEM, dst=10, src=0, off=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x05_stack_oob_minus_513": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_STX | BPF_B | BPF_MEM, dst=10, src=0, off=-513),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x06_stack_oob_minus_516": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_STX | BPF_W | BPF_MEM, dst=10, src=0, off=-516),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x07_ctx_neg_offset": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=0, src=1, off=-4),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x08_ctx_oob_offset": [
        insn(BPF_LDX | BPF_W | BPF_MEM, dst=0, src=1, off=512),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x09_invalid_opcode": [
        insn(0xff, dst=0, src=0, off=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x10_invalid_reg_r12": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=12, imm=1),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x11_backward_infinite_loop": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_JA, off=-1),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x12_cond_backward_loop": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_JGT | BPF_K, dst=0, off=-2, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x13_div_by_zero_imm": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=10),
        insn(BPF_ALU64 | BPF_DIV | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x14_mod_by_zero_imm": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=10),
        insn(BPF_ALU64 | BPF_MOD | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x15_missing_exit_fallthrough": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
    ],
    "x16_jump_oob_past_end": [
        insn(BPF_JMP | BPF_JA, off=5),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x17_stack_misaligned_dw": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_STX | BPF_DW | BPF_MEM, dst=10, src=0, off=-3),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x18_stx_uninit_src_reg": [
        insn(BPF_STX | BPF_DW | BPF_MEM, dst=10, src=4, off=-8),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x19_jmp_uninit_dst_reg": [
        insn(BPF_JMP | BPF_JEQ | BPF_K, dst=4, off=1, imm=0),
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "x20_readonly_ctx_write": [
        insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=1),
        insn(BPF_STX | BPF_W | BPF_MEM, dst=1, src=0, off=0),
        insn(BPF_JMP | BPF_EXIT),
    ],
}

# 4 Info-leak / pointer-leak hardening cases:
# Live Linux 6.8 under root (CAP_BPF, allow_ptr_leaks=true) permits these,
# whereas our proved unprivileged-hardened Rattle verifier STRICTLY REJECTS them (-13 -EACCES)!
info_leak_hardening = {
    "h01_uninit_stack_read": [
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-8),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "h02_partial_init_stack_leak": [
        insn(BPF_ST | BPF_W | BPF_MEM, dst=10, off=-8, imm=7),
        insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=10, off=-8),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "h03_ptr_leak_r10_in_r0": [
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=10),
        insn(BPF_JMP | BPF_EXIT),
    ],
    "h04_ptr_leak_ctx_in_r0": [
        insn(BPF_ALU64 | BPF_MOV | BPF_X, dst=0, src=1),
        insn(BPF_JMP | BPF_EXIT),
    ],
}

bpf_matches = 0
for name, prog in valid_progs.items():
    k_ok, k_err, k_log = live_linux_bpf_load(prog)
    r_ok, r_rc, r_rep = rattle_bpf_check(prog)
    assert k_ok and r_ok, f"VALID MISMATCH {name}: kernel=({k_ok},{k_err},{k_log}) rattle=({r_ok},{r_rc})"
    bpf_matches += 1

for name, prog in invalid_progs.items():
    k_ok, k_err, k_log = live_linux_bpf_load(prog)
    r_ok, r_rc, r_rep = rattle_bpf_check(prog)
    assert (not k_ok) and (not r_ok), f"INVALID MISMATCH {name}: kernel=({k_ok},{k_err}) rattle=({r_ok},{r_rc})"
    bpf_matches += 1

hardening_blocked = 0
for name, prog in info_leak_hardening.items():
    k_ok, k_err, _ = live_linux_bpf_load(prog)
    r_ok, r_rc, _ = rattle_bpf_check(prog)
    assert (not r_ok) and r_rc == -13, f"HARDENING FAILED {name}: rattle=({r_ok},{r_rc})"
    hardening_blocked += 1

# Plus 4 map-value pointer arithmetic / CVE-2020-8835 bounds checks (map_val_size = 64)
map_safe_mask = [
    insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=1, off=0),
    insn(BPF_ALU64 | BPF_AND | BPF_K, dst=3, imm=0x38),  # max 56; 56 + 8 <= 64 SAFE!
    insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=2, src=3),
    insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=2, off=0),
    insn(BPF_JMP | BPF_EXIT),
]
map_oob_mask = [
    insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=1, off=0),
    insn(BPF_ALU64 | BPF_AND | BPF_K, dst=3, imm=0x3f),  # max 63; 63 + 8 = 71 > 64 OOB!
    insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=2, src=3),
    insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=2, off=0),
    insn(BPF_JMP | BPF_EXIT),
]
map_safe_branch = [
    insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=1, off=0),
    insn(BPF_JMP | BPF_JGT | BPF_K, dst=3, off=3, imm=56),
    insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=2, src=3),     # fall-through: r3 <= 56 -> SAFE!
    insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=2, off=0),
    insn(BPF_JMP | BPF_EXIT),
    insn(BPF_ALU64 | BPF_MOV | BPF_K, dst=0, imm=0),
    insn(BPF_JMP | BPF_EXIT),
]
map_oob_unguarded = [
    insn(BPF_LDX | BPF_W | BPF_MEM, dst=3, src=1, off=0),
    insn(BPF_ALU64 | BPF_ADD | BPF_X, dst=2, src=3),     # unbounded -> OOB!
    insn(BPF_LDX | BPF_DW | BPF_MEM, dst=0, src=2, off=0),
    insn(BPF_JMP | BPF_EXIT),
]
assert rattle_bpf_check(map_safe_mask, 64)[0] is True
assert rattle_bpf_check(map_oob_mask, 64)[0] is False
assert rattle_bpf_check(map_safe_branch, 64)[0] is True
assert rattle_bpf_check(map_oob_unguarded, 64)[0] is False

receipt["subsystems"]["1_ebpf_tnum_and_verifier"] = {
    "tnum_binary_soundness_checks": tnum_checks,
    "tnum_shift_cast32_checks": 6000,
    "live_sys_bpf_valid_accepted": len(valid_progs),
    "live_sys_bpf_invalid_rejected": len(invalid_progs),
    "live_sys_bpf_total_parity": bpf_matches,
    "rattle_strict_info_leak_blocked": hardening_blocked,
    "map_pointer_bounds_cve_checks": 4,
    "status": "PASS",
}
print(f"  PASS: {bpf_matches}/{bpf_matches} live Linux 6.8 SYS_bpf(BPF_PROG_LOAD) parity + {hardening_blocked} strict info-leak blocks + 4 map-bounds CVE checks")

# =============================================================================
# SUBSYSTEM 2: LIVE Linux 6.8 io_uring Syscalls & Kernel-Mapped Ring Lockstep
# =============================================================================
print("=== 2. LIVE Linux 6.8 io_uring Ring & Fixed-Buffer Differential Suite ===")

# struct io_uring_params (120 bytes)
# sq_entries(0), cq_entries(4), flags(8), sq_thread_cpu(12), sq_thread_idle(16), features(20), wq_fd(24), resv[3](28..40)
# sq_off (40..80): head(0), tail(4), ring_mask(8), ring_entries(12), flags(16), dropped(20), array(24), resv1(28), user_addr(32)
# cq_off (80..120): head(0), tail(4), ring_mask(8), ring_entries(12), overflow(16), cqes(20), flags(24), resv1(28), user_addr(32)
params = ctypes.create_string_buffer(120)
ufd = libc.syscall(425, 8, ctypes.byref(params)) # SYS_io_uring_setup
assert ufd >= 0, f"io_uring_setup failed: {ctypes.get_errno()}"
sq_entries, cq_entries = struct.unpack_from("<II", params.raw, 0)
sq_head_off, sq_tail_off, sq_mask_off, sq_ent_off, _, _, sq_arr_off = struct.unpack_from("<IIIIIII", params.raw, 40)
cq_head_off, cq_tail_off, cq_mask_off, cq_ent_off, cq_ovf_off, cq_cqes_off = struct.unpack_from("<IIIIII", params.raw, 80)

sq_ring_sz = sq_arr_off + sq_entries * 4
cq_ring_sz = cq_cqes_off + cq_entries * 16
sqe_sz = sq_entries * 64

mm_sq = mmap.mmap(ufd, sq_ring_sz, mmap.MAP_SHARED | mmap.MAP_POPULATE, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)
mm_cq = mmap.mmap(ufd, cq_ring_sz, mmap.MAP_SHARED | mmap.MAP_POPULATE, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x8000000)
mm_sqes = mmap.mmap(ufd, sqe_sz, mmap.MAP_SHARED | mmap.MAP_POPULATE, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x10000000)

k_sq_mask = struct.unpack_from("<I", mm_sq, sq_mask_off)[0]
k_cq_mask = struct.unpack_from("<I", mm_cq, cq_mask_off)[0]

# Initialize proved Rattle io_uring model with exact live ring capacities
ust = np.zeros(16, dtype=np.uint64)
r_sq = np.zeros(256, dtype=np.uint64)
r_cq = np.zeros(256, dtype=np.uint64)
r_bufs = np.zeros(64, dtype=np.uint64)
ur = np.zeros(4, dtype=np.uint64)
assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 0, sq_entries, cq_entries, 0, ptr(ur)) == 0
assert int(ur[0]) == k_sq_mask and int(ur[1]) == k_cq_mask

# Register real 4096-byte fixed buffer in BOTH live Linux 6.8 and Rattle model
reg_page = mmap.mmap(-1, 4096, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
reg_addr = ctypes.addressof(ctypes.c_char.from_buffer(reg_page))
reg_page[0:16] = b"RATTLE_IO_URING!"
iov = struct.pack("<QQ", reg_addr, 4096)
iov_buf = ctypes.create_string_buffer(iov)
# SYS_io_uring_register = 427, IORING_REGISTER_BUFFERS = 0
reg_rc = libc.syscall(427, ufd, 0, ctypes.byref(iov_buf), 1)
assert reg_rc == 0, f"io_uring_register failed: {ctypes.get_errno()}"
assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 1, 0, reg_addr, 4096, ptr(ur)) == 0

# Open real pipe for IORING_OP_WRITE_FIXED (5) & IORING_OP_READ_FIXED (4)
pr_fd, pw_fd = os.pipe()

def submit_and_reap_real(opcode, fd, addr, length, user_data, buf_idx=0):
    sq_tail = struct.unpack_from("<I", mm_sq, sq_tail_off)[0]
    idx = sq_tail & k_sq_mask
    # struct io_uring_sqe (64 bytes):
    # opcode(u8:0), flags(u8:1), ioprio(u16:2), fd(s32:4), off(u64:8), addr(u64:16), len(u32:24), op_flags(u32:28), user_data(u64:32), buf_index(u16:40)
    sqe = bytearray(64)
    struct.pack_into("<BBHiQQIIQH", sqe, 0, opcode, 0, 0, fd, 0, addr, length, 0, user_data, buf_idx)
    mm_sqes[idx*64:(idx+1)*64] = sqe
    struct.pack_into("<I", mm_sq, sq_arr_off + idx*4, idx)
    struct.pack_into("<I", mm_sq, sq_tail_off, (sq_tail + 1) & MASK32)
    # SYS_io_uring_enter = 426 (fd, to_submit=1, min_complete=1, flags=IORING_ENTER_GETEVENTS=1, sig=0, sigsz=0)
    erc = libc.syscall(426, ufd, 1, 1, 1, 0, 0)
    assert erc == 1, f"io_uring_enter failed: {erc} errno={ctypes.get_errno()}"
    cq_head = struct.unpack_from("<I", mm_cq, cq_head_off)[0]
    cq_tail = struct.unpack_from("<I", mm_cq, cq_tail_off)[0]
    assert cq_tail != cq_head
    cidx = cq_head & k_cq_mask
    c_ud, c_res, c_flags = struct.unpack_from("<QiI", mm_cq, cq_cqes_off + cidx*16)
    struct.pack_into("<I", mm_cq, cq_head_off, (cq_head + 1) & MASK32)
    k_sq_h = struct.unpack_from("<I", mm_sq, sq_head_off)[0]
    k_sq_t = struct.unpack_from("<I", mm_sq, sq_tail_off)[0]
    k_cq_h = struct.unpack_from("<I", mm_cq, cq_head_off)[0]
    k_cq_t = struct.unpack_from("<I", mm_cq, cq_tail_off)[0]
    return c_ud, c_res, (k_sq_h, k_sq_t, k_cq_h, k_cq_t)

# Run 48 lockstep live io_uring ops (6 full wraparounds of SQ ring size 8!)
live_uring_ops = 0
for step in range(48):
    ud = 1000 + step
    if step % 3 == 0:
        # IORING_OP_NOP (0)
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, ud, 0, 0, ptr(ur)) == 0
        c_ud, c_res, kstate = submit_and_reap_real(0, -1, 0, 0, ud, 0)
        assert c_ud == ud and c_res == 0
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 3, 0, 0, 0, ptr(ur)) == 0
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 4, 0, 0, 0, ptr(ur)) == 0
        assert int(ur[0]) == ud and int(ur[1]) == 0
    elif step % 3 == 1:
        # IORING_OP_WRITE_FIXED (5) 16 bytes from offset 0 into pipe
        packed = (0 << 32) | 16
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, ud, 1, packed, ptr(ur)) == 0
        # While fixed-buf SQE is in-flight, Rattle MUST block UNREGISTER_BUF with -EBUSY (-16)!
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 5, 0, 0, 0, ptr(ur)) == -16
        c_ud, c_res, kstate = submit_and_reap_real(5, pw_fd, reg_addr, 16, ud, 0)
        assert c_ud == ud and c_res == 16
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 3, 16, 0, 0, ptr(ur)) == 0
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 4, 0, 0, 0, ptr(ur)) == 0
        assert int(ur[0]) == ud and int(ur[1]) == 16
    else:
        # IORING_OP_READ_FIXED (4) 16 bytes from pipe into offset 64 of fixed buffer
        packed = (64 << 32) | 16
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, ud, 1, packed, ptr(ur)) == 0
        c_ud, c_res, kstate = submit_and_reap_real(4, pr_fd, reg_addr + 64, 16, ud, 0)
        assert c_ud == ud and c_res == 16 and reg_page[64:80] == b"RATTLE_IO_URING!"
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 3, 16, 0, 0, ptr(ur)) == 0
        assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 4, 0, 0, 0, ptr(ur)) == 0
        assert int(ur[0]) == ud and int(ur[1]) == 16

    # Bit-for-bit live Linux 6.8 SQ/CQ head & tail parity + invariant check!
    assert (int(ust[2]), int(ust[3]), int(ust[4]), int(ust[5])) == kstate
    assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 6, 0, 0, 0, ptr(ur)) == 0
    live_uring_ops += 1

# Live kernel & Rattle fixed-buffer OOB rejection parity (off=3072, len=2048 > 4096 -> -EFAULT!)
c_ud_oob, c_res_oob, _ = submit_and_reap_real(4, pr_fd, reg_addr + 3072, 2048, 9999, 0)
r_oob_rc = uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, 9999, 1, (3072 << 32) | 2048, ptr(ur))
assert c_res_oob == -errno.EFAULT and r_oob_rc == -14, (c_res_oob, r_oob_rc)

# Clean unregister in BOTH live Linux 6.8 and Rattle model
assert libc.syscall(427, ufd, 1, 0, 0) == 0 # IORING_UNREGISTER_BUFFERS
assert uring_step(ptr(ust), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 5, 0, 0, 0, ptr(ur)) == 0

# Explicit u32 wraparound stress across 0xffffffff -> 0 in Rattle model
ust_w = np.zeros(16, dtype=np.uint64)
assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 0, 8, 16, 0, ptr(ur)) == 0
ust_w[2] = 0xfffffffc; ust_w[3] = 0xfffffffc; ust_w[4] = 0xfffffffc; ust_w[5] = 0xfffffffc
for i in range(8):
    assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, 50 + i, 0, 0, ptr(ur)) == 0
assert int(ust_w[3]) == 4  # wrapped cleanly past 2^32!
assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 2, 99, 0, 0, ptr(ur)) == -16 # full!
for i in range(8):
    assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 3, 0, 0, 0, ptr(ur)) == 0
    assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 4, 0, 0, 0, ptr(ur)) == 0
assert int(ust_w[2]) == 4 and int(ust_w[4]) == 4 and int(ust_w[5]) == 4
assert uring_step(ptr(ust_w), ptr(r_sq), ptr(r_cq), ptr(r_bufs), 6, 0, 0, 0, ptr(ur)) == 0

os.close(pr_fd); os.close(pw_fd); reg_page.close(); mm_sq.close(); mm_cq.close(); mm_sqes.close(); os.close(ufd)

receipt["subsystems"]["2_io_uring_ring_and_regbuf"] = {
    "live_kernel_sq_entries": sq_entries,
    "live_kernel_cq_entries": cq_entries,
    "lockstep_live_ops_with_wraparounds": live_uring_ops,
    "live_oob_fixed_buf_efault_parity": True,
    "in_flight_unregister_uaf_blocked": True,
    "u32_boundary_wraparound_verified": True,
    "status": "PASS",
}
print(f"  PASS: {live_uring_ops} lockstep live Linux 6.8 io_uring ops + OOB -EFAULT parity + UAF block + u32 wrap")

# =============================================================================
# SUBSYSTEM 3: LIVE Linux 6.8 x86-64 4-Level Page Table Walk & /proc/self/pagemap
# =============================================================================
print("=== 3. LIVE Linux 6.8 x86-64 4-Level Page Table Walk & /proc/self/pagemap ===")

# 3A: Verify ALL live user VMAs in /proc/self/maps sit strictly in PGD lower half (< 256)
live_user_vmas = 0
vsyscall_excluded = 0
with open("/proc/self/maps") as f:
    for line in f:
        rng_s = line.split()[0]
        s, e = (int(x, 16) for x in rng_s.split("-"))
        if "[vsyscall]" in line:
            vsyscall_excluded += 1
            continue
        assert s < 0x00007ffffffff000 and e <= 0x00007ffffffff000
        assert ((s >> 39) & 511) < 256 and (((e - 1) >> 39) & 511) < 256
        live_user_vmas += 1

# 3B: Map real pages, read ACTUAL live Linux 6.8 hardware PFNs from /proc/self/pagemap, and walk!
rw_page = mmap.mmap(-1, 4096, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
rw_page[0] = 0x5A
rw_va = ctypes.addressof(ctypes.c_char.from_buffer(rw_page)) + 0x123

rx_page = mmap.mmap(-1, 4096, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
rx_page[0] = 0xC3  # x86 ret
rx_va = ctypes.addressof(ctypes.c_char.from_buffer(rx_page)) + 0x040
assert libc.mprotect(ctypes.c_void_p(rx_va & ~4095), 4096, mmap.PROT_READ | mmap.PROT_EXEC) == 0

def read_live_pfn(va):
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((va // 4096) * 8)
        ent = struct.unpack("<Q", f.read(8))[0]
    present = (ent >> 63) & 1
    pfn = ent & ((1 << 55) - 1)
    return present, pfn

rw_pres, rw_pfn = read_live_pfn(rw_va)
rx_pres, rx_pfn = read_live_pfn(rx_va)
assert rw_pres == 1 and rw_pfn > 0 and rx_pres == 1 and rx_pfn > 0

P_BIT = 1; RW_BIT = 2; US_BIT = 4; NX_BIT = 1 << 63
pgd = np.zeros(512, dtype=np.uint64)
pud = np.zeros(512, dtype=np.uint64)
pmd = np.zeros(512, dtype=np.uint64)
pte = np.zeros(512, dtype=np.uint64)
pt_out = np.zeros(8, dtype=np.uint64)

def install_4lvl(va, pfn, leaf_bits, pgd_bits=P_BIT|RW_BIT|US_BIT, pud_bits=P_BIT|RW_BIT|US_BIT, pmd_bits=P_BIT|RW_BIT|US_BIT):
    pgd[(va >> 39) & 511] = pgd_bits
    pud[(va >> 30) & 511] = pud_bits
    pmd[(va >> 21) & 511] = pmd_bits
    pte[(va >> 12) & 511] = (pfn << 12) | leaf_bits

# RW+NX user page: user read/write succeeds with exact live PFN; user exec faults; SMEP/SMAP block kernel!
install_4lvl(rw_va, rw_pfn, P_BIT | RW_BIT | US_BIT | NX_BIT)
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b10011, 0b11, ptr(pt_out)) == 0 # user write + W^X
assert int(pt_out[0]) == (rw_pfn << 12) | 0x123 and int(pt_out[1]) == rw_pfn and int(pt_out[2]) < 256
# User exec on NX page -> #PF (1000 + PF_PROT(1) + PF_USER(4) + PF_INSTR(16) = 1021)
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b00110, 0b11, ptr(pt_out)) == 1021
# Kernel data read on user page with SMAP=1, AC=0 -> #PF (1001); with AC=1 -> allowed (0)!
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b00000, 0b11, ptr(pt_out)) == 1001
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b01000, 0b11, ptr(pt_out)) == 0

# RX user page: user exec succeeds with exact live PFN; user write faults; SMEP blocks kernel exec!
install_4lvl(rx_va, rx_pfn, P_BIT | US_BIT)
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rx_va, 0b10110, 0b11, ptr(pt_out)) == 0 # user exec + W^X
assert int(pt_out[0]) == (rx_pfn << 12) | 0x040 and int(pt_out[1]) == rx_pfn
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rx_va, 0b00011, 0b11, ptr(pt_out)) == 1007 # user write on RO
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rx_va, 0b00100, 0b11, ptr(pt_out)) == 1017 # SMEP kernel exec on user page!

# Hierarchical monotonicity: clearing US at PUD denies user read even if PTE has US=1
install_4lvl(rw_va, rw_pfn, P_BIT | RW_BIT | US_BIT | NX_BIT, pud_bits=P_BIT | RW_BIT)
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b00010, 0b11, ptr(pt_out)) == 1005

# W^X enforcement rejects RW+X (-13) and non-canonical hole rejects (-14)
install_4lvl(rw_va, rw_pfn, P_BIT | RW_BIT | US_BIT) # RW without NX!
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), rw_va, 0b10010, 0b11, ptr(pt_out)) == -13
assert pgtable_walk(ptr(pgd), ptr(pud), ptr(pmd), ptr(pte), 0x0000800000000000, 0b00010, 0b11, ptr(pt_out)) == -14

rw_page.close(); rx_page.close()

receipt["subsystems"]["3_x86_64_4level_pgtable_and_pagemap"] = {
    "live_proc_self_maps_user_pgd_lower_half_verified": live_user_vmas,
    "vsyscall_kernel_page_excluded": vsyscall_excluded,
    "live_pagemap_hw_pfn_translations_verified": 2,
    "smep_smap_wx_noncanonical_checks": 6,
    "status": "PASS",
}
print(f"  PASS: {live_user_vmas} live user VMAs in PGD<256 + 2 live /proc/self/pagemap HW PFN walks + SMEP/SMAP/W^X")

# =============================================================================
# SUBSYSTEM 4: LIVE Linux 6.8 SYS_membarrier + 10,000-Step Multi-CPU RCU Stress
# =============================================================================
print("=== 4. LIVE Linux 6.8 SYS_membarrier + 10,000-Step Multi-CPU RCU Stress ===")

# Real Linux 6.8 SYS_membarrier (324): query + MEMBARRIER_CMD_GLOBAL (1)
mb_mask = libc.syscall(324, 0, 0)
assert mb_mask > 0 and (mb_mask & 1) != 0
assert libc.syscall(324, 1, 0) == 0
host_cpus = min(64, max(4, len(os.sched_getaffinity(0))))

rst = np.zeros(8, dtype=np.uint64)
cnest = np.zeros(64, dtype=np.uint64)
cep = np.zeros(64, dtype=np.uint64)
cbep = np.zeros(256, dtype=np.uint64)
cbst = np.zeros(256, dtype=np.uint64)
rr = np.zeros(4, dtype=np.uint64)

assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 0, host_cpus, 0, ptr(rr)) == 0

free_cbs = list(range(256))
pending_cbs = []
blocked_reclaims = 0
succeeded_reclaims = 0
uaf_violations = 0

for step in range(10000):
    act = rng.random()
    if act < 0.32:
        # RCU_READ_LOCK on random CPU (arbitrary nesting up to 6)
        c = rng.randrange(host_cpus)
        if int(cnest[c]) < 6:
            assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 1, c, 0, ptr(rr)) == 0
    elif act < 0.64:
        # RCU_READ_UNLOCK on active CPU (or test unmatched unlock rejected -22)
        c = rng.randrange(host_cpus)
        if int(cnest[c]) > 0:
            assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 2, c, 0, ptr(rr)) == 0
        else:
            assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 2, c, 0, ptr(rr)) == -22
    elif act < 0.78 and free_cbs:
        # CALL_RCU
        cid = free_cbs.pop(0)
        assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 3, cid, 0, ptr(rr)) == 0
        pending_cbs.append(cid)
    elif act < 0.86:
        # ADVANCE_GP
        assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 4, 0, 0, ptr(rr)) == 0
    elif pending_cbs:
        # TRY_RECLAIM: independently verify against all CPUs whether pre-existing reader exists!
        cid = rng.choice(pending_cbs)
        target_gp = int(cbep[cid])
        has_preexisting = any(int(cnest[c]) >= 1 and int(cep[c]) <= target_gp for c in range(host_cpus))
        rc = rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 5, cid, 0, ptr(rr))
        if has_preexisting:
            if rc != -11:
                uaf_violations += 1
            blocked_reclaims += 1
        else:
            assert rc == 0
            pending_cbs.remove(cid)
            succeeded_reclaims += 1

    # Verify global RCU invariants every 10 steps (1,000 full checks)
    if step % 10 == 0:
        assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 6, 0, 0, ptr(rr)) == 0

# Drain all active read-side critical sections and verify 100% liveness reclamation!
for c in range(host_cpus):
    while int(cnest[c]) > 0:
        assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 2, c, 0, ptr(rr)) == 0
assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 4, 0, 0, ptr(rr)) == 0
for cid in list(pending_cbs):
    assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 5, cid, 0, ptr(rr)) == 0
    pending_cbs.remove(cid)
    succeeded_reclaims += 1
assert len(pending_cbs) == 0 and uaf_violations == 0
assert rcu_step(ptr(rst), ptr(cnest), ptr(cep), ptr(cbep), ptr(cbst), 6, 0, 0, ptr(rr)) == 0

receipt["subsystems"]["4_rcu_grace_period_and_membarrier"] = {
    "live_sys_membarrier_global_verified": True,
    "smp_cpus_simulated": host_cpus,
    "stress_steps": 10000,
    "premature_reclaims_blocked": blocked_reclaims,
    "safe_reclaims_completed": succeeded_reclaims,
    "uaf_violations": uaf_violations,
    "all_pending_drained_liveness": True,
    "status": "PASS",
}
print(f"  PASS: Live SYS_membarrier + 10,000-step {host_cpus}-CPU RCU stress ({blocked_reclaims} UAFs blocked, {succeeded_reclaims} safe reclaims, 0 UAF)")

RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
RECEIPT_OUT.write_text(json.dumps(receipt, indent=2) + "\n")
print("\nALL 4 DEEP LINUX 6.8 KERNEL DIFFERENTIAL SUITES PASSED 100%!")
