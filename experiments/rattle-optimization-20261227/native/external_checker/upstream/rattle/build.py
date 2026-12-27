#!/usr/bin/env python3
"""Build and prove one Rattle C-ABI library (cdylib) with the checked toolchain of this site.

Adapted from /mnt/geth-vol1/claude-recheck-20261226/f16/impl/build.py: the same nine stages, the same
flags (-O3 --no-fallback, --threads 1, no --unproved, no --fallback, no --axiom) and the same toolchain
locations (read from toolchain.local.json). Only the crate name, the source files, the proof/spec files
and the folders are parameters, so the next crate can reuse this file unchanged.

Run it only through the gate (one of our compiles at a time; waits while other agents' compilers run):
  /mnt/geth-vol1/claude-recheck-20261226/gated.sh LOG \
      python3 -B /mnt/geth-vol1/claude-recheck-20261226/tcb/pilot/build.py --crate NAME --src DIR/NAME.rt [options]
gated.sh exits 75 if the gate did not open (nothing ran): retry later.

Options
  --crate NAME       crate name. Proof files see it as Rattle.NAME.crate.given / Rattle.NAME.crate.needs
  --src FILE         the crate root (.rt)
  --extra FILE       one more input to hash into the receipt (repeatable): module files, generators, tests
  --antt NAME=PATH   a proof file passed as --antt NAME=PATH (repeatable). NAME is its logical name
                     (Lib.antt, Invariants.antt). Default: Lib.antt=<src folder>/Lib.antt, plus
                     Invariants.antt=<src folder>/Invariants.antt when that file exists.
  --spec NAME=PATH   a spec file passed as --spec NAME=PATH (repeatable; default none; not used by the pilot)
  --out DIR          outputs and the compiler's caches (default: the src folder)
  --record DIR       logs/ and the receipt (default: --out)
  --to STAGE         stop after: theorem typing verdict execute bodies object imports base shared
  --timeout S        seconds per stage (default 600)
  --toolchain FILE   site file (default: toolchain.local.json beside this script)
  --mutants FILE     after a complete build, check that each one-edit copy in FILE fails `theorem`
                     (JSON list of {name, what, old, new[, target]}; target = "src" (default) or an --antt NAME)
  --only-mutants     run just the mutants, against the source that the last complete build in --record proved
  --tag TEXT         free text kept in the receipt (e.g. a probe name)
  --gate-wait S      before each stage, wait up to S seconds for other compilers to finish (default 900)
Every run writes RECORD/build_receipt.json (the last run) and a copy in RECORD/receipts/.
Exit codes: 0 every requested stage passed (a complete build also passed the axioms check);
            1 a stage failed (full output in RECORD/logs/STAGE.txt); 3 memory gate not met or another
            compiler still running after --gate-wait seconds (default 900; nothing more was run, retry); 4 the build completed but NAME.so.axioms has a
            line outside the known no-axiom layout (treat as an axiom until read by a person);
            5 a mutant survived.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys, time

HERE = Path(__file__).resolve().parent
ORDER = ['theorem', 'typing', 'verdict', 'execute', 'bodies', 'object', 'imports', 'base', 'shared']
FORBIDDEN_FLAGS = ('--unproved', '--fallback', '--axiom', '--allow-holes', '--sliced')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair(text):
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected NAME=PATH, got ' + text)
    name, path = text.split('=', 1)
    return name, str(Path(path).resolve())


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--crate', required=True)
ap.add_argument('--src', required=True)
ap.add_argument('--extra', action='append', default=[])
ap.add_argument('--antt', action='append', type=pair, default=None)
ap.add_argument('--spec', action='append', type=pair, default=[])
ap.add_argument('--out', default=None)
ap.add_argument('--record', default=None)
ap.add_argument('--to', default='shared', choices=ORDER)
ap.add_argument('--timeout', type=int, default=600)
ap.add_argument('--toolchain', default=str(HERE / 'toolchain.local.json'))
ap.add_argument('--mutants', default=None)
ap.add_argument('--only-mutants', action='store_true')
ap.add_argument('--tag', default='')
ap.add_argument('--gate-wait', type=int, default=900)
opt = ap.parse_args()

N = opt.crate
SRC = Path(opt.src).resolve()
OUT = Path(opt.out).resolve() if opt.out else SRC.parent
REC = Path(opt.record).resolve() if opt.record else OUT
OUT.mkdir(parents=True, exist_ok=True)
(REC / 'logs').mkdir(parents=True, exist_ok=True)
if opt.antt is None:
    opt.antt = [('Lib.antt', str(SRC.parent / 'Lib.antt'))]
    if (SRC.parent / 'Invariants.antt').exists():
        opt.antt.append(('Invariants.antt', str(SRC.parent / 'Invariants.antt')))
os.chdir(OUT)

site = json.loads(Path(opt.toolchain).read_text())
home = Path(site['home']); r = home / 'rattle-cdylib'
profile = Path(site['profile']); logic_root = Path(site['logic_root'])
core = home / 'dblock_proved'; host = home / 'repo/rattle/logic/linux/host/src'
logic = ['--checked-logic', logic_root / 'vchk_fresh', '--logic-hashes', logic_root / 'verdict.hashes']
for name, folder in json.loads(profile.read_text())['logic']:
    logic += ['--logic', name + '=' + folder]
logic += ['--logic', f'RattleLinuxHost={host}']
unit = ['--threads', '1', '--crate-name', N, '--library-crates', 'core']
interface = ['--interface', core / 'core.rti']
proof_files = [x for name, path in opt.antt for x in ('--antt', name + '=' + path)]
spec_files = [x for name, path in opt.spec for x in ('--spec', name + '=' + path)]
theory = [*unit, *interface, '--contracts', core / 'core.contracts', *logic, *spec_files, *proof_files]
verdict = [r, 'verdict', '-O3', '--no-fallback', *unit, *logic]

inputs = {'src:' + SRC.name: SRC}
for name, path in opt.antt: inputs['antt:' + name] = Path(path)
for name, path in opt.spec: inputs['spec:' + name] = Path(path)
for e in opt.extra: inputs['extra:' + Path(e).name] = Path(e).resolve()
inputs['build.py'] = Path(__file__).resolve()
inputs['toolchain'] = Path(opt.toolchain).resolve()
receipt = {'crate': N, 'tag': opt.tag, 'src': str(SRC), 'out': str(OUT), 'record': str(REC),
           'options': {k: (v if not isinstance(v, list) else [list(x) if isinstance(x, tuple) else x for x in v]) for k, v in vars(opt).items()},
           'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'commands': [], 'mutations': [], 'complete': False,
           'sha256': {'inputs': {k: sha(p) for k, p in inputs.items() if p.exists()},
                      'toolchain': {k: sha(f) for k, f in [('rattle-cdylib', r), ('core.theorem', core / 'core.theorem'),
                                    ('core.contracts', core / 'core.contracts'), ('core.rti', core / 'core.rti'), ('core.rtc', core / 'core.rtc'),
                                    ('core.rto', core / 'core.rto'), ('logic hashes', logic_root / 'verdict.hashes'), ('profile.json', profile)]},
                      'outputs': {}}}
made = set()


def save():
    for p in (N + '.theorem', N + '.typing', N + '.elf', N + '.rtb', N + '.rto', N + '.o', 'base.so', N + '.so', N + '.so.axioms'):
        if Path(p).exists() and p in made:
            receipt['sha256']['outputs'][p] = sha(p)
    receipt['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    name = 'mutants_receipt.json' if opt.only_mutants else 'build_receipt.json'
    text = json.dumps(receipt, indent=2, default=str) + '\n'
    (REC / name).write_text(text)
    (REC / 'receipts').mkdir(exist_ok=True)
    (REC / 'receipts' / (receipt['started_utc'].replace(':', '') + '_' + (opt.tag or 'run') + '_' + name)).write_text(text)


def gate():
    """Wait (up to --gate-wait seconds, polling every 10 s) until no other rattle-cdylib stage runs and
    MemAvailable >= 12 GiB; exit 3 if that does not happen. Our own stages never run beside another compiler."""
    waited = 0
    while True:
        avail = int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
        # tcb/rattle copy of the pilot's build.py: running compilers are matched by exact process name (as gated.sh does),
        # not by command-line substring, which also matched other agents' waiting gate wrappers (a mutual-courtesy deadlock)
        busy = subprocess.run(['pgrep', '-x', 'rattle-cdylib'], capture_output=True, text=True).stdout.split()
        busy = [b for b in busy if int(b) != os.getpid()]
        if avail >= 12582912 and not busy:
            if waited:
                receipt.setdefault('gate_waits_s', []).append(waited)
            return
        if waited >= opt.gate_wait:
            why = 'memory gate not met %d KiB' % avail if avail < 12582912 else 'another compiler is running (pids %s)' % ' '.join(busy)
            print(why, '- waited', waited, 's', flush=True); receipt['stopped'] = why; save(); raise SystemExit(3)
        if waited == 0:
            print('gate: waiting for', 'memory' if avail < 12582912 else 'other compiler pids ' + ' '.join(busy), flush=True)
        time.sleep(10); waited += 10


def run(key, cmd, bad=False, log=None, outputs=()):
    cmd = [str(c) for c in cmd]
    for c in cmd:
        assert not any(c == f or c.startswith(f + '=') for f in FORBIDDEN_FLAGS), 'forbidden flag ' + c
    if cmd[0] == str(r) and cmd[1] in ('verdict', 'object'):
        assert '--no-fallback' in cmd and '-O3' in cmd
    gate(); begin = time.monotonic()
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=opt.timeout)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc = 'timeout'
        out = ((e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')) + '\n[timeout after %d s]' % opt.timeout
    row = {'stage': key, 'rc': rc, 'seconds': round(time.monotonic() - begin, 3), 'command': ' '.join(cmd)}
    Path(log or REC / 'logs' / (key + '.txt')).write_text(out[:2000000])
    goals = [l.strip() for l in out.splitlines() if re.match(r'\s*goal ', l)]
    errors = [l.strip() for l in out.splitlines() if l.startswith('error')]
    if rc != 0:
        row['diagnostic'] = errors[0][:400] if errors else (out.strip().splitlines()[0][:400] if out.strip() else '')
        row['first_failing_goal'] = goals[0][:600] if goals else None
        row['failing_goals'] = len(goals)
    print({k: v for k, v in row.items() if k != 'command'}, flush=True)
    if bad:
        row['killed'] = bool(rc == 1 and 'has goals that its tactic' in out)
        receipt['mutations'].append(row)
        return out
    receipt['commands'].append(row)
    if rc != 0:
        print(out[:6000]); print('.....'); print(out[-1500:]); save(); raise SystemExit(1)
    made.update(outputs)
    return out


KNOWN_TOP = [re.compile(x) for x in (
    r"^this verdict is conditional: the program's MIR keeps `main`'s contract if these axioms hold$",
    r"^proved C-ABI exports \(unconditional safe Rattle bodies; foreign caller must uphold C ABI & pointer/slice validity\)$",
    r"^export [A-Za-z0-9_]+::[A-Za-z0-9_]+, as symbol `[A-Za-z0-9_]+`$",
    r"^Each also says that what it gives is valid at its type, and that it doesn't exit unless it is unconfined\.$",
    r"^No theorem covers the executable\. It also trusts the backend, the link, libc and all other code in the image\.$")]


def axioms_check():
    """The no-axiom layout seen in f16conv.so.axioms: every line that is not indented must be one of KNOWN_TOP,
    and indented lines may only follow an `export` line. Anything else is reported as a possible axiom."""
    text = Path(N + '.so.axioms').read_text(encoding='utf-8', errors='replace').splitlines()
    unexpected, exports, in_export = [], [], False
    for i, line in enumerate(text, 1):
        if not line.strip():
            continue
        if line.startswith(' '):
            if not in_export:
                unexpected.append((i, line))
            continue
        if not any(k.match(line) for k in KNOWN_TOP):
            unexpected.append((i, line)); in_export = False; continue
        in_export = line.startswith('export ')
        if in_export:
            exports.append(line.split('`')[1])
    declared = re.findall(r'#\[unsafe\(no_mangle\)\][^{]*?pub extern "C" fn ([A-Za-z0-9_]+)', SRC.read_text(encoding='utf-8'), re.S)
    nm = subprocess.run(['nm', '-D', '--defined-only', N + '.so'], capture_output=True, text=True).stdout
    dyn = sorted(set(l.split()[-1] for l in nm.splitlines() if re.search(r' T ', l)))
    res = {'lines': len(text), 'unexpected_lines': unexpected, 'exports_listed': exports,
           'exports_declared_in_source': declared, 'missing_exports': sorted(set(declared) - set(exports)),
           'dynamic_text_symbols_of_so': [s for s in dyn if s in declared or s in exports],
           'axioms_listed': len(unexpected), 'ok': not unexpected and sorted(set(declared)) == sorted(set(exports))}
    return res


stages = [
    ('theorem', [r, 'theorem', *theory, '--output', N + '.theorem', SRC], (N + '.theorem',)),
    ('typing', [r, 'typing', *theory, '--output', N + '.typing', N + '.theorem'], (N + '.typing',)),
    ('verdict', [*verdict, '--output', N + '.elf', core / 'core.theorem', N + '.theorem'], (N + '.elf',)),
    ('execute', ['./' + N + '.elf'], ()),
    ('bodies', [r, 'bodies', *unit, *interface, '--codegen-interface', core / 'core.rtc', '--output', N + '.rtb', SRC], (N + '.rtb',)),
    ('object', [r, 'object', '-O3', '--no-fallback', *unit, '--output', N + '.rto', N + '.rtb'], (N + '.rto',)),
    ('imports', [r, 'imports', '--library', '--crate-name', N, '--output', N + '.o', core / 'core.rto', N + '.rto'], (N + '.o',)),
    ('base', ['cc', '-shared', '-Wl,-z,nodelete', N + '.o', '-pthread', '-o', 'base.so'], ('base.so',)),
    ('shared', [*verdict, '--image', 'base.so', '--output', N + '.so', core / 'core.theorem', N + '.theorem'], (N + '.so', N + '.so.axioms')),
]
rc_final = 0
if not opt.only_mutants:
    for key, cmd, outs in stages:
        run(key, cmd, outputs=outs)
        if key == opt.to:
            break
    receipt['complete'] = opt.to == 'shared'
    if receipt['complete']:
        receipt['axioms_check'] = axioms_check()
        print('axioms check:', json.dumps(receipt['axioms_check']), flush=True)
        if not receipt['axioms_check']['ok']:
            rc_final = 4
    save()
if opt.mutants or opt.only_mutants:
    mpath = Path(opt.mutants or (SRC.parent / 'mutants.json')).resolve()
    if opt.only_mutants:
        proved = json.loads((REC / 'build_receipt.json').read_text())
        assert proved['complete'] and proved['sha256']['inputs']['src:' + SRC.name] == sha(SRC), 'the source is not the one that the last complete build proved'
    Path('mutants').mkdir(exist_ok=True)
    texts = {'src': SRC.read_text(encoding='utf-8')}
    for name, path in opt.antt:
        texts[name] = Path(path).read_text(encoding='utf-8')
    for m in json.loads(mpath.read_text(encoding='utf-8')):
        target = m.get('target', 'src')
        assert texts[target].count(m['old']) == 1, m['name']
        mutated = texts[target].replace(m['old'], m['new'])
        src_m, antt_m = SRC, list(opt.antt)
        if target == 'src':
            src_m = Path('mutants') / (m['name'] + '.rt'); src_m.write_text(mutated, encoding='utf-8')
        else:
            mp = (Path('mutants') / (m['name'] + '.' + target)).resolve(); mp.write_text(mutated, encoding='utf-8')
            antt_m = [(n, str(mp) if n == target else p) for n, p in opt.antt]
        th = [*unit, *interface, '--contracts', core / 'core.contracts', *logic, *spec_files,
              *[x for n, p in antt_m for x in ('--antt', n + '=' + p)]]
        run(m['name'], [r, 'theorem', *th, '--output', 'mutants/' + m['name'] + '.theorem', src_m], bad=True,
            log=REC / 'logs' / ('mutant_' + m['name'] + '.txt'))
        # tcb/rattle copy: each mutant gets its own fresh proof cache (~86 MB for this crate); overwrite its files empty
        # after the run (the result is already in the log and the receipt) to stay inside the disk budget
        for f in sorted((Path('mutants') / (m['name'] + '.theorem.cache')).rglob('*')):
            if f.is_file():
                f.write_bytes(b'')
        receipt['mutations'][-1].update({'what': m.get('what', ''), 'target': target, 'edit': {'old': m['old'], 'new': m['new']}})
    receipt['mutants_all_killed'] = all(x['killed'] for x in receipt['mutations'])
    save()
    if not receipt['mutants_all_killed']:
        rc_final = 5
print({0: 'BUILD-OK', 4: 'BUILD-DONE-BUT-AXIOMS-FILE-UNEXPECTED', 5: 'MUTANT-SURVIVED'}[rc_final], flush=True)
raise SystemExit(rc_final)
