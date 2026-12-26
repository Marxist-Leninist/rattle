# PUBLISHED COPY of a script of the independent verifier, edited for publication.
# Site paths and the names of two toolchain folders were replaced by the placeholders
# <toolchain>, <profile>, <logic>, <core> and <checked-logic>; the name of the test host's build
# recipe was replaced by neutral words and the name of its build gate by GATE. Apart from that
# and this comment block nothing was changed. The script ran on the test host with the real
# values; this copy has not been run and will not run until the placeholders are filled in.
"""mutants.py - the verifier's own mutants of f16conv.rt (none is one of the implementer's twelve).
  python3 -B mutants.py prepare                         writes the sources, checks every 'old' text occurs exactly once (no compiler)
  GATE python3 -B mutants.py run NAME [NAME..]  theorem stage on the named ones; each must fail with return code 1
Flags of the theorem stage are those of the build recipe of the test host. A one-edit mutant of group 'fresh' gets its own new cache
folder; the others and the three vacuity files (many edits: every conclusion of an export replaced by a false statement)
use one common cache folder."""
from pathlib import Path
import hashlib, json, os, re, subprocess, sys, time
os.chdir(Path(__file__).resolve().parent)
EQ, AND, IMP, LE = '\u2261', '\u00d7', '\u2192', '\u2264'
SRC = Path('../build/f16conv.rt'); src = SRC.read_text(encoding='utf-8')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
M = [
 # --- planted faults in the code ---
 ('v01_overflow_threshold_144', 'fresh', 'narrow32: too-big threshold 144 in place of 143 (65536.0 .. is sent to the normal arm)', '    } else if e >= 143 {', '    } else if e >= 144 {', 'narrow32'),
 ('v02_too_small_threshold_103', 'fresh', 'narrow32: too-small threshold 103 in place of 102 (the arm e = 102 returns zero)', '    } else if e >= 102 {', '    } else if e >= 103 {', 'narrow32'),
 ('v03_nan_payload_div_4096', 'fresh', 'narrow32: NaN payload divided by 4096 in place of 8192', '            s * 32768 + 31744 + 512 + (f / 8192) % 512', '            s * 32768 + 31744 + 512 + (f / 4096) % 512', 'narrow32'),
 ('v04_infinity_pattern_31743', 'fresh', 'narrow32: infinity returns 31743 in place of 31744', '        if f == 0 {\n            s * 32768 + 31744\n        } else {', '        if f == 0 {\n            s * 32768 + 31743\n        } else {', 'narrow32'),
 ('v05_widen_subnormal_arm_exponent_102_plus_j', 'fresh', 'widen_subnormal: arm j = 3 uses exponent 102 + j (105*2^23) in place of 103 + j (106*2^23)', 's * 2147483648 + 889192448 + (f - 8) * 1048576', 's * 2147483648 + 880803840 + (f - 8) * 1048576', 'widen_subnormal'),
 ('v06_negative_zero_loses_sign', 'fresh', 'widen16: zero returns 0 whatever the sign', '            s * 2147483648\n        } else {\n            widen_subnormal(s, f)', '            0\n        } else {\n            widen_subnormal(s, f)', 'widen16'),
 ('v07_ties_to_odd_in_deepest_arm', 'fresh', 'rne24: a tie goes to the odd neighbour (half the smallest subnormal would give 1)', '    } else if r < 8388608 {\n        q\n    } else if q % 2 == 1 {', '    } else if r < 8388608 {\n        q\n    } else if q % 2 == 0 {', 'rne24'),
 ('v10_widen_export_drops_bit_15', 'fresh', 'f16_widen: argument reduced mod 32768 (sign bit lost)', '    widen16(x % 65536)', '    widen16(x % 32768)', 'f16_widen'),
 ('v08_truncate_in_subnormal_arm', 'shared', 'rne17: no rounding increment above half', '    if r > 65536 {\n        q + 1\n    }', '    if r > 65536 {\n        q\n    }', 'rne17'),
 ('v09_nan_sign_dropped', 'shared', 'narrow32: NaN result without the sign', '            s * 32768 + 31744 + 512 + (f / 8192) % 512', '            31744 + 512 + (f / 8192) % 512', 'narrow32'),
 ('v11_narrow_export_drops_bit_31', 'shared', 'f16_narrow: argument reduced mod 2^31 (sign bit lost)', '    narrow32(x % 4294967296)', '    narrow32(x % 2147483648)', 'f16_narrow'),
 ('v12_widen_infinity_as_normal', 'shared', 'widen16: exponent 31 treated as a normal number', '    } else if e < 31 {', '    } else if e < 32 {', 'widen16'),
 ('v13_normal_boundary_112', 'shared', 'narrow32: exponent 112 sent to the normal arm', '    } else if e >= 113 {', '    } else if e >= 112 {', 'narrow32'),
 ('v14_narrow_normal_sign_dropped', 'shared', 'narrow_normal: result without the sign', '    s * 32768 + (e - 112) * 1024 + rne13(f)', '    (e - 112) * 1024 + rne13(f)', 'narrow_normal'),
 ('v17_subnormal_arm_without_hidden_bit', 'shared', 'narrow_subnormal: arm e = 107 rounds f, not 8388608 + f', '        s * 32768 + rne19(8388608 + f)', '        s * 32768 + rne19(f)', 'narrow_subnormal'),
 ('v18_roundtrip_one_ulp_added', 'shared', 'f16_roundtrip: narrows widen(x) + 1 (wrong only for the two infinities)', '    f16_narrow(f16_widen(x))', '    f16_narrow(f16_widen(x) + 1)', 'f16_roundtrip'),
 ('o01_roundtrip_intermediate_overflow', 'shared', 'f16_roundtrip: adds and subtracts 2^64 - 2^31 around widen(x): same mathematical value, but the sum leaves the u64 range for negative patterns', '    f16_narrow(f16_widen(x))', '    f16_narrow(f16_widen(x) + 18446744071562067968 - 18446744071562067968)', 'f16_roundtrip'),
 # --- contract edits, code untouched ---
 ('k01_roundtrip_nan_without_quiet_bit', 'fresh', 'contract of f16_roundtrip: quiet claims the NaN comes back without the quiet bit (false)', f'* 32768 + 31744 + 512 + ((x % 65536) % 1024) % 512 }}', f'* 32768 + 31744 + ((x % 65536) % 1024) % 512 }}', 'f16_roundtrip'),
 ('k04_narrow_infinity_only_bounded', 'fresh', 'contract of f16_narrow: case_inf gives only a lower bound (weaker, still true); the round trip of infinity can no longer follow', f'((x % 4294967296) % 8388608) {EQ} 0 {IMP} result {EQ} ((x % 4294967296) / 2147483648) * 32768 + 31744 }}', f'((x % 4294967296) % 8388608) {EQ} 0 {IMP} ((x % 4294967296) / 2147483648) * 32768 + 31744 {LE} result }}', 'f16_roundtrip'),
 ('k02_roundtrip_same_for_every_argument', 'shared', 'contract of f16_roundtrip: same without its premise (claims NaNs come back unchanged; false)', f'ensures same {{ x % 32768 {LE} 31744 {IMP} result {EQ} x % 65536 }}', f'ensures same {{ result {EQ} x % 65536 }}', 'f16_roundtrip'),
 ('k05_widen_silent_on_subnormal_32', 'shared', 'contract of f16_widen: case_sub5 starts at 33 (weaker, still true); the round trip of pattern 32 can no longer follow', f'(((x % 65536) / 1024) % 32) {EQ} 0 {AND} 32 {LE} ((x % 65536) % 1024)', f'(((x % 65536) / 1024) % 32) {EQ} 0 {AND} 33 {LE} ((x % 65536) % 1024)', 'f16_roundtrip'),
 ('k06_narrow_sub107_high_loose', 'shared', 'contract of f16_narrow: sub107_high with + 524288 in place of + 262144 (weaker, still true)', f'(8388608 + ((x % 4294967296) % 8388608)) {LE} (result - ((x % 4294967296) / 2147483648) * 32768) * 524288 + 262144 }}', f'(8388608 + ((x % 4294967296) % 8388608)) {LE} (result - ((x % 4294967296) / 2147483648) * 32768) * 524288 + 524288 }}', 'f16_roundtrip'),
 ('z01_narrow_normal_tie_claims_odd', 'shared', 'contract of f16_narrow: normal_tie claims an odd result (false)', f'((x % 4294967296) % 8388608) % 8192 {EQ} 4096 {IMP} result % 2 {EQ} 0 }}', f'((x % 4294967296) % 8388608) % 8192 {EQ} 4096 {IMP} result % 2 {EQ} 1 }}', 'f16_narrow'),
]
def vacuity(export):
    """every clause of the export that has a premise keeps the premise and concludes 1 = 0"""
    lines = src.split('\n'); i = lines.index(f'pub extern "C" fn {export}(x: u64) -> u64') + 1; names = []
    while lines[i] != '{':
        m = re.match(r'^(    ensures (\w+) \{ )(.*) \}$', lines[i]); assert m
        if f' {IMP} ' in m.group(3):
            prem = m.group(3).rsplit(f' {IMP} ', 1)[0]; lines[i] = f'{m.group(1)}{prem} {IMP} result < 0 }}'; names.append(m.group(2))
        i += 1
    return '\n'.join(lines), names
VAC = ['f16_widen', 'f16_narrow', 'f16_roundtrip']
def prepare():
    plan = []
    for name, group, what, old, new, fn in M:
        assert src.count(old) == 1, (name, src.count(old)); assert old != new
        text = src.replace(old, new); Path(f'{group}/{name}.rt').write_text(text, encoding='utf-8')
        plan.append({'name': name, 'group': group, 'what': what, 'old': old, 'new': new, 'expect_function': fn, 'sha256': sha(f'{group}/{name}.rt')})
    for export in VAC:
        text, names = vacuity(export); name = 'vacf_' + export
        Path(f'shared/{name}.rt').write_text(text, encoding='utf-8')
        plan.append({'name': name, 'group': 'shared', 'what': f'vacuity file: the {len(names)} clauses of {export} that have a premise conclude result < 0 (false of every natural number)', 'falsified': names, 'expect_function': export, 'sha256': sha(f'shared/{name}.rt')})
    Path('mutants.json').write_text(json.dumps({'source_sha256': sha(SRC), 'mutants': plan}, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('prepared', len(plan), 'files; one-edit mutants:', len(M), 'fresh:', sum(1 for m in M if m[1] == 'fresh'))
def run(names):
    os.environ['TMPDIR'] = str(Path('tmp').resolve())
    home = Path('<toolchain>'); r = home/'rattle-cdylib'
    profile = Path('<profile>/profile.json')
    logic_root = Path('<logic>')
    core = home/'<core>'; host = home/'repo/rattle/logic/linux/host/src'
    logic = ['--checked-logic', logic_root/'<checked-logic>', '--logic-hashes', logic_root/'verdict.hashes']
    for n, folder in json.loads(profile.read_text())['logic']: logic += ['--logic', n + '=' + folder]
    logic += ['--logic', f'RattleLinuxHost={host}']
    N = 'f16conv'
    unit = ['--threads', '1', '--crate-name', N, '--library-crates', 'core']
    interface = ['--interface', core/'core.rti']
    theory = [*unit, *interface, '--contracts', core/'core.contracts', *logic, '--antt', 'Lib.antt=Lib.antt']
    plan = {m['name']: m for m in json.loads(Path('mutants.json').read_text(encoding='utf-8'))['mutants']}
    rec_path = Path('mutants_receipt.json'); rec = json.loads(rec_path.read_text(encoding='utf-8')) if rec_path.exists() else {}
    for name in names:
        m = plan[name]; assert sha(f"{m['group']}/{name}.rt") == m['sha256']
        avail = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
        if avail < 12582912: print('memory gate not met', avail, flush=True); raise SystemExit(3)
        busy = subprocess.run(['pgrep', '-f', 'rattle-cdylib (theorem|typing|verdict|bodies|object)'], capture_output=True, text=True).stdout.split()
        if [p for p in busy if int(p) != os.getpid()]: print('another compiler is running', flush=True); raise SystemExit(3)
        out = f'fresh/{name}.theorem' if m['group'] == 'fresh' else 'shared/out.theorem'
        cache_before = Path(out + '.cache').exists() and any(Path(out + '.cache').iterdir())
        begin = time.monotonic()
        p = subprocess.run([str(c) for c in [r, 'theorem', *theory, '--output', out, f"{m['group']}/{name}.rt"]], text=True, capture_output=True, timeout=900)
        text = p.stdout + p.stderr
        Path(f"{m['group']}/{name}.log.txt").write_text(text[:4000000], encoding='utf-8')
        fns = re.findall(r'^error: `([^`]+)` has goals that its tactic', text, re.M)
        goals = re.findall(r'^\s*goal ([^\s,]+), line (\d+)', text, re.M)
        row = {'rc': p.returncode, 'seconds': round(time.monotonic() - begin, 3), 'group': m['group'], 'cache_folder_was_empty': not cache_before,
               'has_goals_message': 'has goals that its tactic' in text, 'functions_with_open_goals': fns, 'open_goals': len(goals),
               'open_goal_names': sorted(set(g[0] for g in goals)), 'counterexamples_shown': text.count('The hypotheses hold, and the goal fails'),
               'expected_function_reported': m['expect_function'] in fns, 'theorem_output_written': Path(out).exists() and Path(out).stat().st_mtime > time.time() - (time.monotonic() - begin) - 1}
        row['killed'] = bool(p.returncode == 1 and row['has_goals_message'] and row['expected_function_reported'])
        if 'falsified' in m:
            want = set('returns-clause-' + n for n in m['falsified'])
            got = set(g[0] for g in goals) if m['expect_function'] in fns else set()
            row['falsified_clauses'] = len(want); row['falsified_clauses_not_reported_open'] = sorted(want - got)
        rec[name] = row; rec_path.write_text(json.dumps(rec, indent=1) + '\n', encoding='utf-8')
        print(name, {k: row[k] for k in ('rc', 'seconds', 'killed', 'functions_with_open_goals', 'open_goals')}, flush=True)
    print('BATCH-DONE', flush=True)
if sys.argv[1] == 'prepare': prepare()
else: run(sys.argv[2:])
