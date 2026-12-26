from pathlib import Path
import subprocess
src = Path('<work>/x86/c1/rattle/experiments/x86-integer-semantics/differential.c').read_text()
M = [('t1_af_sub_ignores_borrow_in', '((a&15)<(v&15)+cin)', '((a&15)<(v&15))'),
     ('t2_of_off_by_one', 'signed_result >= (__int128)(M>>1)', 'signed_result > (__int128)(M>>1)'),
     ('t3_32bit_keeps_upper', 'w==32?(uint64_t)r:', 'w==99?(uint64_t)r:'),
     ('t4_cf_sub_ignores_borrow_in', '(a<v+cin)', '(a<v)'),
     ('t5_parity_7_bits', 'i<8;i++) p^=', 'i<7;i++) p^='),
     ('t6_sf_from_bit_w_minus_2', '((r&(M>>1))!=0)*SF', '((r&(M>>2))!=0)*SF'),
     ('t7_zf_of_unmasked_sum', '(r==0)*ZF', '(tmp==0)*ZF'),
     ('t8_small_writes_zero_upper', '(root&~(uint64_t)mask)|(uint64_t)r', '(uint64_t)r'),
     ('t9_carry_in_lost', 'cin=(op==ADC||op==SBB)?c:0', 'cin=0*c')]
for name, old, new in M:
    assert src.count(old) == 1, (name, src.count(old))
    Path(name + '.c').write_text(src.replace(old, new))
    c = subprocess.run(['nice', '-n', '19', 'cc', '-std=gnu11', '-O2', '-Wall', '-Wextra', name + '.c', '-o', name + '.bin'], capture_output=True, text=True)
    if c.returncode: print(name, 'COMPILE-FAIL', c.stderr[:200]); continue
    r = subprocess.run(['nice', '-n', '19', './' + name + '.bin'], capture_output=True, text=True, timeout=60)
    print(f"{name}: rc={r.returncode} detected={'yes' if r.returncode == 1 and r.stderr.startswith('FAIL') else 'NO'} first={r.stderr.splitlines()[0][:110] if r.stderr else r.stdout.splitlines()[0][:80]}")
