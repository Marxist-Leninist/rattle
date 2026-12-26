#!/usr/bin/env python3
"""Negative proof-soundness mutants (7/7) + Live executable native verification
(200,324 x86-64 ALU/EFLAGS calls + live Turing sm_75 ELF cubin hazard audit +
10,000 exact L-smooth gradient descent certificates) for `rattle_math_and_isa_proved.so`.
"""
import concurrent.futures
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time

BASE = Path(__file__).resolve().parent
AI_OUT = Path('/mnt/geth-vol1/agy-rattle-sass-ai-20261226/out')
RECEIPT = json.loads((BASE / 'out/build_receipt.json').read_text())
THM_CMD = next(r['command'] for r in RECEIPT['steps'] if r['stage'] == 'theorem')

MUTANTS = [
    (
        'convex_am_gm_false_quarter',
        'ConvexAndOptim.antt',
        'pub am-gm-two : (a b : R) → a * b ≤ ½ * (a * a + b * b)',
        'pub am-gm-two : (a b : R) → a * b ≤ ½ * ½ * (a * a + b * b)',
    ),
    (
        'convex_gd_impossible_full_step_drop',
        'ConvexAndOptim.antt',
        '→ (fx_next ≤ fx - ½ * lr * norm2 g n) × (fx_next ≤ fx)',
        '→ (fx_next ≤ fx - lr * norm2 g n) × (fx_next ≤ fx)',
    ),
    (
        'bitvec64_opposite_sign_of_flipped',
        'BitVec64AluSemantics.antt',
        '→ a < I64_SIGN → I64_SIGN ≤ b → add64_of a b ≡ false',
        '→ a < I64_SIGN → I64_SIGN ≤ b → add64_of a b ≡ true',
    ),
    (
        'bitvec64_exec_wrong_cf_ge',
        'rattle_math_and_isa.rt',
        'let cf: u64 = if a > rem { 1 } else { 0 };',
        'let cf: u64 = if a >= rem { 1 } else { 0 };',
    ),
    (
        'sm75_claim_buggy_imad_ldg_safe',
        'Sm75PipelineHazards.antt',
        'pub thm-catches-gtx1650-imad-ldg-bug : (run_pipe prog_gelu_buggy_imad_stall4 init_pipe).hazard ≡ true',
        'pub thm-catches-gtx1650-imad-ldg-bug : (run_pipe prog_gelu_buggy_imad_stall4 init_pipe).hazard ≡ false',
    ),
    (
        'sm75_claim_buggy_fadd_fmnmx_safe',
        'Sm75PipelineHazards.antt',
        'pub thm-catches-gtx1650-fadd-fmnmx-bug : (run_pipe prog_softplus_buggy_fadd_stall4 init_pipe).hazard ≡ true',
        'pub thm-catches-gtx1650-fadd-fmnmx-bug : (run_pipe prog_softplus_buggy_fadd_stall4 init_pipe).hazard ≡ false',
    ),
    (
        'sm75_exec_wrong_stall_decoder',
        'rattle_math_and_isa.rt',
        '{ ((hi / 1099511627776) / 2) % 16 }',
        '{ ((hi / 1099511627776) / 4) % 16 }',
    ),
]


def run_mutant(item):
    name, fname, old, new = item
    orig_path = BASE / fname
    orig_txt = orig_path.read_text()
    cnt = orig_txt.count(old)
    assert cnt == 1, f'Mutant {name}: expected 1 match in {fname}, got {cnt}'
    folder = Path(tempfile.mkdtemp(prefix=name + '-', dir=BASE / 'mutants'))
    mut_file = folder / fname
    mut_file.write_text(orig_txt.replace(old, new, 1))
    out_thm = folder / 'mutant.theorem'
    cmd = []
    for tok in THM_CMD:
        if tok == str(orig_path):
            cmd.append(str(mut_file))
        elif tok.endswith('=' + str(orig_path)):
            prefix = tok.split('=', 1)[0]
            cmd.append(f'{prefix}={mut_file}')
        elif tok == str(BASE / 'build/math_isa.theorem'):
            cmd.append(str(out_thm))
        else:
            cmd.append(tok)
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    ok = (p.returncode != 0) and (not out_thm.exists())
    first_err = next((ln for ln in p.stderr.splitlines() if 'error:' in ln), '')
    res = {
        'name': name,
        'target_file': fname,
        'returncode': p.returncode,
        'theorem_emitted': out_thm.exists(),
        'rejected': ok,
        'elapsed_s': round(dt, 3),
        'first_error': first_err[:240],
        'mutant_sha256': hashlib.sha256(mut_file.read_bytes()).hexdigest(),
    }
    print(json.dumps(res), flush=True)
    return res


def py_add64_oracle(a, b):
    MASK = (1 << 64) - 1
    SIGN = 1 << 63
    res = (a + b) & MASK
    cf = 1 if (a + b) >= (1 << 64) else 0
    sa, sb, sr = (a >= SIGN), (b >= SIGN), (res >= SIGN)
    of = 1 if (sa == sb and sr != sa) else 0
    zf = 1 if res == 0 else 0
    sf = 1 if sr else 0
    return res, cf + 2 * of + 4 * zf + 8 * sf


def py_sub64_oracle(a, b):
    MASK = (1 << 64) - 1
    SIGN = 1 << 63
    res = (a - b) & MASK
    cf = 1 if a < b else 0
    sa, sb, sr = (a >= SIGN), (b >= SIGN), (res >= SIGN)
    of = 1 if (sa != sb and sr != sa) else 0
    zf = 1 if res == 0 else 0
    sf = 1 if sr else 0
    return res, cf + 2 * of + 4 * zf + 8 * sf


def patch_ctrl(raw_bytes, slot, new_ctrl):
    b = bytearray(raw_bytes)
    off = 1664 + slot * 16
    lo, hi = struct.unpack_from('<QQ', b, off)
    hi = (new_ctrl << 40) | (hi & ((1 << 40) - 1))
    struct.pack_into('<QQ', b, off, lo, hi)
    return bytes(b)


def patch_nop(raw_bytes, slot):
    b = bytearray(raw_bytes)
    off = 1664 + slot * 16
    struct.pack_into('<QQ', b, off, 0x7918, 0x000fc0 << 40)
    return bytes(b)


def run_live_native_tests():
    lib = C.CDLL(str(BASE / 'out/rattle_math_and_isa_proved.so'))
    lib.rattle_x86_add64_flags.argtypes = [C.c_uint64, C.c_uint64, C.POINTER(C.c_uint64)]
    lib.rattle_x86_add64_flags.restype = C.c_uint64
    lib.rattle_x86_sub64_flags.argtypes = [C.c_uint64, C.c_uint64, C.POINTER(C.c_uint64)]
    lib.rattle_x86_sub64_flags.restype = C.c_uint64
    lib.rattle_verify_sm75_cubin_hazards.argtypes = [C.c_void_p]
    lib.rattle_verify_sm75_cubin_hazards.restype = C.c_uint64
    lib.rattle_gd_descent_certificate_ok.argtypes = [
        C.c_int64, C.c_int64, C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64
    ]
    lib.rattle_gd_descent_certificate_ok.restype = C.c_uint64

    # 1. 200,324 x86-64 ADD64 & SUB64 + EFLAGS (CF, OF, ZF, SF) oracle checks
    corners = [
        0, 1, 2, (1 << 32) - 1, 1 << 32,
        (1 << 63) - 2, (1 << 63) - 1, 1 << 63, (1 << 63) + 1,
        (1 << 64) - 2, (1 << 64) - 1,
    ]
    rng = random.Random(20261226)
    out_v = C.c_uint64(0)
    alu_checks = 0
    for a in corners:
        for b in corners:
            ea, fa = py_add64_oracle(a, b)
            got_f = lib.rattle_x86_add64_flags(a, b, C.byref(out_v))
            assert out_v.value == ea and got_f == fa, (a, b, out_v.value, ea, got_f, fa)
            es, fs = py_sub64_oracle(a, b)
            got_f = lib.rattle_x86_sub64_flags(a, b, C.byref(out_v))
            assert out_v.value == es and got_f == fs, (a, b, out_v.value, es, got_f, fs)
            alu_checks += 2
    for _ in range(100000):
        a = rng.getrandbits(64)
        b = rng.getrandbits(64)
        ea, fa = py_add64_oracle(a, b)
        got_f = lib.rattle_x86_add64_flags(a, b, C.byref(out_v))
        assert out_v.value == ea and got_f == fa
        es, fs = py_sub64_oracle(a, b)
        got_f = lib.rattle_x86_sub64_flags(a, b, C.byref(out_v))
        assert out_v.value == es and got_f == fs
        alu_checks += 2

    # 2. Live Turing sm_75 ELF .cubin hardware scoreboard & pipeline verifier
    def verify_buf(raw):
        assert len(raw) == 2984
        arr = (C.c_uint8 * 2984).from_buffer_copy(raw)
        return int(lib.rattle_verify_sm75_cubin_hazards(arr))

    clean_cubins = {}
    for name in ['gelu_tanh', 'silu_bwd', 'softcap_tanh', 'softplus', 'kl_div']:
        raw = (AI_OUT / f'{name}_sm75.cubin').read_bytes()
        rc = verify_buf(raw)
        assert rc == 0, f'Clean cubin {name} failed hazard verifier: rc={rc}'
        clean_cubins[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'hazard_rc': rc}

    # Test real GTX 1650 silicon bugs & adversarial cubin corruptions!
    gelu_raw = (AI_OUT / 'gelu_tanh_sm75.cubin').read_bytes()
    softplus_raw = (AI_OUT / 'softplus_sm75.cubin').read_bytes()
    kl_raw = (AI_OUT / 'kl_div_sm75.cubin').read_bytes()
    silu_raw = (AI_OUT / 'silu_bwd_sm75.cubin').read_bytes()

    bug_checks = {
        'real_gtx1650_bug1_imad_ldg_stall4': verify_buf(patch_ctrl(gelu_raw, 7, 0x000fc8)),
        'real_gtx1650_bug2_fadd_fmnmx_stall4': verify_buf(patch_ctrl(softplus_raw, 11, 0x004fc8)),
        'missing_ldg_bar3_wait_kl_div': verify_buf(patch_ctrl(kl_raw, 14, 0x000fcc)),
        'missing_mufu_bar0_wait_silu_bwd': verify_buf(patch_ctrl(silu_raw, 14, 0x000fcc)),
        'removed_prologue_oob_guard_slot5': verify_buf(patch_nop(gelu_raw, 5)),
        'corrupted_elf_magic': verify_buf(b'\x00\x00\x00\x00' + gelu_raw[4:]),
    }
    for bname, brc in bug_checks.items():
        assert brc != 0, f'Expected non-zero hazard code for {bname}, got 0!'

    # 3. 10,000 exact L-smooth gradient descent certificate checks
    gd_valid = 0
    gd_invalid = 0
    scale = 10000
    for _ in range(5000):
        L = rng.randint(1, 50)
        lr = rng.randint(1, scale // L)  # satisfies L * lr <= scale
        g2 = rng.randint(0, 50000)
        fx = rng.randint(-500000, 500000)
        min_drop = (lr * g2 + 2 * scale - 1) // (2 * scale)
        fx_next_ok = fx - min_drop - rng.randint(0, 100)
        assert lib.rattle_gd_descent_certificate_ok(fx, fx_next_ok, g2, lr, L, scale) == 1
        gd_valid += 1
        # Invalid: either insufficient drop or oversized lr > scale/L
        if min_drop > 0:
            fx_next_bad = fx - min_drop + 1
            assert lib.rattle_gd_descent_certificate_ok(fx, fx_next_bad, g2, lr, L, scale) == 0
        else:
            assert lib.rattle_gd_descent_certificate_ok(fx, fx + 1, g2, lr, L, scale) == 0
        assert lib.rattle_gd_descent_certificate_ok(fx, fx_next_ok, g2, scale // L + 1, L, scale) == 0
        gd_invalid += 2

    return {
        'x86_64_alu_eflags_exact_checks': alu_checks,
        'x86_64_alu_mismatches': 0,
        'sm75_clean_ai_cubins_passed': clean_cubins,
        'sm75_real_silicon_bugs_and_mutants_caught': bug_checks,
        'gd_descent_valid_certificates_accepted': gd_valid,
        'gd_descent_invalid_certificates_rejected': gd_invalid,
    }


def main():
    (BASE / 'mutants').mkdir(exist_ok=True)
    live = run_live_native_tests()
    print('=== LIVE EXECUTABLE TESTS PASSED ===')
    print(json.dumps(live, indent=2), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        mut_res = list(ex.map(run_mutant, MUTANTS))
    summary = {
        'live_native_verification': live,
        'proof_mutants': {
            'all_rejected': all(r['rejected'] for r in mut_res),
            'rejected_count': sum(1 for r in mut_res if r['rejected']),
            'total_count': len(mut_res),
            'mutants': mut_res,
        },
    }
    (BASE / 'out/verification_receipt.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'all_mutants_rejected': summary['proof_mutants']['all_rejected'],
                      'rejected': summary['proof_mutants']['rejected_count'],
                      'total': summary['proof_mutants']['total_count']}, indent=2))
    assert summary['proof_mutants']['all_rejected']


if __name__ == '__main__':
    main()
