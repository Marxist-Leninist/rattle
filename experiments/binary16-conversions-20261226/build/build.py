# PUBLISHED COPY, edited for publication. This exact file has not been run.
#
# The builds recorded in build_receipt.json and clean_build_receipt.json used the test host's
# version of this script (SHA-256 46efddfdc7c2b2601fa3597d22f99c4e3e45fccb89f8ab8275eff8d800a97569
# in those receipts). This copy differs from it in these places and in no other:
#   1. this comment block was added;
#   2. in the text below, the name of the test host's build recipe was replaced by
#      "the site's passing build recipe", and the name of its build gate by GATE
#      (GATE = the wrapper a site uses to let one compiler or prover run at a time);
#   3. the names of two toolchain folders were literals in the code: the folder of the stub
#      `core` crate and the folder of the already-checked logic files. They are now read from
#      toolchain.local.json (keys "core_folder" and "checked_logic_folder");
#   4. in the description of --mutants below, "prove that every one-edit copy listed in
#      mutants.json fails" now reads "check that every one-edit copy listed in mutants.json
#      fails the theorem stage".
# No site path is written in this file. Site paths are placeholders in toolchain.example.json:
# copy that file to toolchain.local.json and replace every <...> by the location on your machine.
"""Build the f16conv library (IEEE binary16 <-> binary32 bit patterns) with the checked toolchain.

Same stages and flags as the site's passing build recipe; only the crate name and the file names
differ. The toolchain locations of this site are read from toolchain.local.json.

Run it only through the gate:   GATE python3 -B build.py [--to STAGE] [--mutants] [--timeout S]
  --to STAGE   stop after theorem | typing | verdict | execute | bodies | object | imports | base | shared
  --mutants    after a complete build, check that every one-edit copy listed in mutants.json fails the theorem stage
  --only-mutants   run just the mutants against the source that the last complete build proved
Exit 3 means "memory gate not met" or "another compiler is running": nothing was done, retry later.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys, time
os.chdir(Path(__file__).resolve().parent)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument('--to', default='shared'); ap.add_argument('--mutants', action='store_true')
ap.add_argument('--only-mutants', action='store_true'); ap.add_argument('--timeout', type=int, default=90)
opt = ap.parse_args()
site = json.loads(Path('toolchain.local.json').read_text())
home = Path(site['home']); r = home/'rattle-cdylib'
profile = Path(site['profile']); logic_root = Path(site['logic_root'])
core = home/site['core_folder']; host = home/'repo/rattle/logic/linux/host/src'
logic = ['--checked-logic', logic_root/site['checked_logic_folder'], '--logic-hashes', logic_root/'verdict.hashes']
for n, folder in json.loads(profile.read_text())['logic']: logic += ['--logic', n + '=' + folder]
logic += ['--logic', f'RattleLinuxHost={host}']
N = 'f16conv'
unit = ['--threads', '1', '--crate-name', N, '--library-crates', 'core']
interface = ['--interface', core/'core.rti']
theory = [*unit, *interface, '--contracts', core/'core.contracts', *logic, '--antt', 'Lib.antt=Lib.antt']
verdict = [r, 'verdict', '-O3', '--no-fallback', *unit, *logic]
inputs = [p for p in (N + '.rt', 'Lib.antt', 'build.py', 'gen_f16.py', 'toolchain.local.json', 'mutants.json') if Path(p).exists()]
receipt = {'crate': N, 'options': vars(opt), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'commands': [], 'mutations': [], 'complete': False,
           'sha256': {'inputs': {p: sha(p) for p in inputs},
                      'toolchain': {k: sha(f) for k, f in [('rattle-cdylib', r), ('core.theorem', core/'core.theorem'),
                                    ('core.contracts', core/'core.contracts'), ('core.rti', core/'core.rti'), ('core.rtc', core/'core.rtc'),
                                    ('core.rto', core/'core.rto'), ('logic hashes', logic_root/'verdict.hashes'), ('profile.json', profile)]},
                      'outputs': {}}}
Path('logs').mkdir(exist_ok=True); Path('mutants').mkdir(exist_ok=True)
def save():
    for p in (N + '.theorem', N + '.typing', N + '.elf', N + '.rtb', N + '.rto', N + '.o', 'base.so', N + '.so', N + '.so.axioms'):
        if Path(p).exists() and p in made: receipt['sha256']['outputs'][p] = sha(p)
    if N + '.so.axioms' in made and Path(N + '.so.axioms').exists(): receipt['axioms_bytes'] = Path(N + '.so.axioms').stat().st_size
    name = 'mutants_receipt.json' if opt.only_mutants else 'build_receipt.json'
    Path(name).write_text(json.dumps(receipt, indent=2, default=str) + '\n')
made = set()
def gate():
    avail = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    if avail < 12582912: print('memory gate not met', avail, flush=True); save(); raise SystemExit(3)
    busy = subprocess.run(['pgrep', '-f', 'rattle-cdylib (theorem|typing|verdict|bodies|object)'], capture_output=True, text=True).stdout.split()
    if [p for p in busy if int(p) != os.getpid()]: print('another compiler is running', flush=True); save(); raise SystemExit(3)
def run(name, cmd, bad=False, log=None, outputs=()):
    gate(); begin = time.monotonic()
    try:
        p = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, timeout=opt.timeout)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = 'timeout', ((e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')) + '\n[timeout after %d s]' % opt.timeout
    row = {'stage': name, 'rc': rc, 'seconds': round(time.monotonic() - begin, 3)}
    print(row, flush=True)
    Path(log or 'logs/' + name.split()[0].replace(' ', '_') + ('_base' if name == 'shared base' else '_verdict' if name.startswith('shared verdict') else '') + '.txt').write_text(out[:2000000])
    if bad:
        goals = [l.strip() for l in out.splitlines() if re.match(r'\s*goal ', l)]
        errors = [l.strip() for l in out.splitlines() if l.startswith('error')]
        row['diagnostic'] = errors[0][:300] if errors else (out.splitlines()[0][:300] if out else '')
        row['first_failing_goal'] = goals[0][:420] if goals else None
        row['failing_goals'] = len(goals)
        row['killed'] = bool(rc == 1 and 'has goals that its tactic' in out)
        receipt['mutations'].append(row)
        print('   ', row['diagnostic'], '\n   ', (row['first_failing_goal'] or '')[:200], flush=True)
    else:
        receipt['commands'].append(row)
        if rc != 0:
            print(out[:6000]); print('.....'); print(out[-1500:]); save(); raise SystemExit(1)
        made.update(outputs)
order = ['theorem', 'typing', 'verdict', 'execute', 'bodies', 'object', 'imports', 'base', 'shared']
stages = [
    ('theorem', [r, 'theorem', *theory, '--output', N + '.theorem', N + '.rt'], (N + '.theorem',)),
    ('typing', [r, 'typing', *theory, '--output', N + '.typing', N + '.theorem'], (N + '.typing',)),
    ('verdict -O3 --no-fallback', [*verdict, '--output', N + '.elf', core/'core.theorem', N + '.theorem'], (N + '.elf',)),
    ('execute', ['./' + N + '.elf'], ()),
    ('bodies', [r, 'bodies', *unit, *interface, '--codegen-interface', core/'core.rtc', '--output', N + '.rtb', N + '.rt'], (N + '.rtb',)),
    ('object', [r, 'object', '-O3', '--no-fallback', *unit, '--output', N + '.rto', N + '.rtb'], (N + '.rto',)),
    ('imports', [r, 'imports', '--library', '--crate-name', N, '--output', N + '.o', core/'core.rto', N + '.rto'], (N + '.o',)),
    ('shared base', ['cc', '-shared', '-Wl,-z,nodelete', N + '.o', '-pthread', '-o', 'base.so'], ('base.so',)),
    ('shared verdict -O3 --no-fallback', [*verdict, '--image', 'base.so', '--output', N + '.so', core/'core.theorem', N + '.theorem'], (N + '.so', N + '.so.axioms')),
]
if not opt.only_mutants:
    for key, (name, cmd, outs) in zip(order, stages):
        run(name, cmd, outputs=outs)
        if key == opt.to: break
    receipt['complete'] = opt.to == 'shared'
    save()
if opt.mutants or opt.only_mutants:
    if opt.only_mutants:
        proved = json.loads(Path('build_receipt.json').read_text())
        assert proved['complete'] and proved['sha256']['inputs'][N + '.rt'] == sha(N + '.rt'), 'the source is not the one that the last complete build proved'
    src = Path(N + '.rt').read_text(encoding='utf-8')
    for m in json.loads(Path('mutants.json').read_text(encoding='utf-8')):
        assert src.count(m['old']) == 1, m['name']
        Path('mutants/' + m['name'] + '.rt').write_text(src.replace(m['old'], m['new']), encoding='utf-8')
        run(m['name'], [r, 'theorem', *theory, '--output', 'mutants/' + m['name'] + '.theorem', 'mutants/' + m['name'] + '.rt'], bad=True, log='mutants/' + m['name'] + '.log.txt')
        receipt['mutations'][-1].update({'what': m['what'], 'edit': {'old': m['old'], 'new': m['new']}, 'sha256': sha('mutants/' + m['name'] + '.rt')})
    receipt['mutants_all_killed'] = all(x['killed'] for x in receipt['mutations'])
    save()
print('BUILD-OK' if not (opt.mutants or opt.only_mutants) or receipt['mutants_all_killed'] else 'MUTANT-SURVIVED', flush=True)
