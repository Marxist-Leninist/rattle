# PUBLISHED COPY of a script of the independent verifier, edited for publication.
# Site paths and the names of two toolchain folders were replaced by the placeholders
# <toolchain>, <profile>, <logic>, <core> and <checked-logic>; the name of the test host's build
# recipe was replaced by neutral words and the name of its build gate by GATE. Apart from that
# and this comment block nothing was changed. The script ran on the test host with the real
# values; this copy has not been run and will not run until the placeholders are filled in.
"""rerun_impl.py - re-runs the theorem stage on copies of the implementer's twelve mutant sources (impl/*.rt),
in the verifier's common cache folder. Run through the gate: GATE python3 -B rerun_impl.py NAME..."""
from pathlib import Path
import json, os, re, subprocess, sys, time
os.chdir(Path(__file__).resolve().parent)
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
rec_path = Path('impl_mutants_rerun.json'); rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
for name in sys.argv[1:]:
    avail = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    if avail < 12582912: print('memory gate not met', avail, flush=True); raise SystemExit(3)
    busy = subprocess.run(['pgrep', '-f', 'rattle-cdylib (theorem|typing|verdict|bodies|object)'], capture_output=True, text=True).stdout.split()
    if [p for p in busy if int(p) != os.getpid()]: print('another compiler is running', flush=True); raise SystemExit(3)
    begin = time.monotonic()
    p = subprocess.run([str(c) for c in [r, 'theorem', *theory, '--output', 'shared/out.theorem', f'impl/{name}.rt']], text=True, capture_output=True, timeout=900)
    text = p.stdout + p.stderr
    Path(f'impl/{name}.log.txt').write_text(text[:4000000], encoding='utf-8')
    fns = re.findall(r'^error: `([^`]+)` has goals that its tactic', text, re.M)
    goals = re.findall(r'^\s*goal ([^\s,]+), line (\d+)', text, re.M)
    rec[name] = {'rc': p.returncode, 'seconds': round(time.monotonic() - begin, 3), 'has_goals_message': 'has goals that its tactic' in text,
                 'functions_with_open_goals': fns, 'open_goal_names': sorted(set(g[0] for g in goals)), 'open_goals': len(goals)}
    rec_path.write_text(json.dumps(rec, indent=1) + '\n')
    print(name, rec[name], flush=True)
print('BATCH-DONE', flush=True)
