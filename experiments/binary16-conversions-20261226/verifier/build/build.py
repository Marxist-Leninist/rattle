# PUBLISHED COPY of a script of the independent verifier, edited for publication.
# Site paths and the names of two toolchain folders were replaced by the placeholders
# <toolchain>, <profile>, <logic>, <core> and <checked-logic>; the name of the test host's build
# recipe was replaced by neutral words and the name of its build gate by GATE. Apart from that
# and this comment block nothing was changed. The script ran on the test host with the real
# values; this copy has not been run and will not run until the placeholders are filled in.
"""Verifier's own rebuild of f16conv. Stages and flags are those of the passing build recipe of the test host
(its build.py); only the crate name and the file names differ. No mutants here.
Run only through the gate: GATE python3 -B build.py"""
from pathlib import Path
import hashlib, time, json, subprocess, os, sys
os.chdir(Path(__file__).resolve().parent)
Path('tmp').mkdir(exist_ok=True); Path('logs').mkdir(exist_ok=True)
os.environ['TMPDIR'] = str(Path('tmp').resolve())      # compiler / linker scratch files stay in this folder
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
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
verdict = [r, 'verdict', '-O3', '--no-fallback', *unit, *logic]
receipt = {'crate': N, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'commands': [], 'complete': False,
           'sha256': {'inputs': {p: sha(p) for p in (N + '.rt', 'Lib.antt', 'build.py')},
                      'toolchain': {k: sha(f) for k, f in [('rattle-cdylib', r), ('core.theorem', core/'core.theorem'),
                                    ('core.contracts', core/'core.contracts'), ('core.rti', core/'core.rti'), ('core.rtc', core/'core.rtc'),
                                    ('core.rto', core/'core.rto'), ('logic hashes', logic_root/'verdict.hashes'), ('profile.json', profile)]},
                      'outputs': {}}}
def save(): Path('build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
def gate():
    avail = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    if avail < 12582912: print('memory gate not met', avail, flush=True); save(); raise SystemExit(3)
    busy = subprocess.run(['pgrep', '-f', 'rattle-cdylib (theorem|typing|verdict|bodies|object)'], capture_output=True, text=True).stdout.split()
    if [p for p in busy if int(p) != os.getpid()]: print('another compiler is running', flush=True); save(); raise SystemExit(3)
def run(name, cmd, log):
    gate(); begin = time.monotonic()
    p = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, timeout=600)
    row = {'stage': name, 'rc': p.returncode, 'seconds': round(time.monotonic() - begin, 3)}
    print(row, flush=True)
    Path('logs/' + log + '.txt').write_text('$ ' + ' '.join(str(c) for c in cmd) + '\n' + p.stdout + p.stderr)
    receipt['commands'].append(row)
    if p.returncode: print((p.stdout + p.stderr)[-2800:]); save(); raise SystemExit(1)
run('theorem', [r, 'theorem', *theory, '--output', N + '.theorem', N + '.rt'], 'theorem')
run('typing', [r, 'typing', *theory, '--output', N + '.typing', N + '.theorem'], 'typing')
run('verdict -O3 --no-fallback', [*verdict, '--output', N + '.elf', core/'core.theorem', N + '.theorem'], 'verdict')
run('execute', ['./' + N + '.elf'], 'execute')
run('bodies', [r, 'bodies', *unit, *interface, '--codegen-interface', core/'core.rtc', '--output', N + '.rtb', N + '.rt'], 'bodies')
run('object', [r, 'object', '-O3', '--no-fallback', *unit, '--output', N + '.rto', N + '.rtb'], 'object')
run('imports', [r, 'imports', '--library', '--crate-name', N, '--output', N + '.o', core/'core.rto', N + '.rto'], 'imports')
run('shared base', ['cc', '-shared', '-Wl,-z,nodelete', N + '.o', '-pthread', '-o', 'base.so'], 'shared_base')
run('shared verdict -O3 --no-fallback', [*verdict, '--image', 'base.so', '--output', N + '.so', core/'core.theorem', N + '.theorem'], 'shared_verdict')
for p in (N + '.theorem', N + '.typing', N + '.elf', N + '.rtb', N + '.rto', N + '.o', 'base.so', N + '.so', N + '.so.axioms'):
    if Path(p).exists(): receipt['sha256']['outputs'][p] = sha(p)
receipt['complete'] = True; save()
print('BUILD-OK', flush=True)
