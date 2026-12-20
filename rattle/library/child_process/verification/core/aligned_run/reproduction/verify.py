#!/usr/bin/env python3
"""Fresh core contracts and selected actual-core aligned_run validation.

This is explicitly selected-function evidence. It cannot establish full core.
Original source, prior artifacts, and checked logic are read-only inputs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
TARGETS = ['slice-disjoint-unproved-aligned_run']
SUPERVISOR_SHA256 = '618af47909f01a300b38ba0964a87ba011f54fab106e719a91b927852e6737ed'


def configure(config):
    global BASE, SOURCE, SUPERVISOR, HELPER, COMPILER, PRIOR
    BASE = Path(config['input_bundle']).resolve(strict=True)
    SOURCE = Path(config['source_root']).resolve(strict=True)
    SUPERVISOR = Path(config['resource_helper']).resolve(strict=True)
    PRIOR = Path(config['logic_receipt']).resolve(strict=True)
    HELPER = BASE / 'verification/rattle_lifecycle/verify.py'
    COMPILER = BASE / 'toolchain/compiler'
    if sha(SUPERVISOR) != SUPERVISOR_SHA256:
        raise RuntimeError('Reviewed resource supervisor changed')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def check_command(command, supervisor):
    if command[0] != str(COMPILER) or command[1] not in ('interface', 'contracts', 'theorem', 'typing'):
        raise RuntimeError('Unexpected compiler/action')
    forbidden = supervisor.FORBIDDEN - {'--only'}
    if any(arg.split('=', 1)[0] in forbidden for arg in command):
        raise RuntimeError('Forbidden weakening flag')
    if supervisor.option(command, '--threads') != '1':
        raise RuntimeError('Expected serial compiler')
    if command[1] == 'theorem':
        selected = [command[i + 1] for i, word in enumerate(command[:-1]) if word == '--only']
        if selected != TARGETS:
            raise RuntimeError('Wrong selected functions')
    elif any(arg.split('=', 1)[0] == '--only' for arg in command):
        raise RuntimeError('Selection only belongs to the theorem step')


def validate_prepared_steps(previous, previous_root, expected, helper):
    """Reuse successful preparation steps, never the failed theorem verdict.

    The overall receipt is allowed to say failed: only its separately completed
    interface/contracts rows authorize these artifacts. Exact commands, measured
    successful exits, saved logs, final metrics and all six outputs are checked.
    """
    if previous.get('status') not in ('passed', 'failed'):
        raise RuntimeError('Preparation receipt is not a completed attempt')
    rows = previous.get('steps', [])
    if [row.get('name') for row in rows[:2]] != ['core_interface', 'core_contracts']:
        raise RuntimeError('Preparation steps are absent or out of order')
    bound = {}
    for row, (name, command, outputs) in zip(rows[:2], expected):
        if (row.get('name') != name or row.get('status') != 'passed'
                or row.get('accepted') is not True or row.get('returncode') != 0
                or row.get('timed_out') is not False):
            raise RuntimeError('Preparation step did not pass: ' + name)
        helper.require_same('prepared command', command, row.get('command'))
        measured = row.get('measurements', {})
        if (measured.get('compiler_returncode') != 0
                or measured.get('supervision', {}).get('status') != 'completed'):
            raise RuntimeError('Preparation compiler did not complete: ' + name)
        command_path = previous_root / (name + '.command.json')
        metrics_path = previous_root / (name + '.metrics.json')
        log_path = previous_root / (name + '.log')
        helper.require_same('prepared command record', command, json.loads(command_path.read_text()))
        helper.require_same('prepared metrics record', measured, json.loads(metrics_path.read_text()))
        helper.require_same('prepared log', row.get('log_sha256'), sha(log_path))
        helper.require_same('prepared output set', sorted(map(str, outputs)), sorted(row.get('output_hashes', {})))
        for path in outputs:
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError('Missing prepared output: ' + str(path))
            helper.require_same('prepared output', row['output_hashes'][str(path)], sha(path))
        for path in [command_path, metrics_path, log_path, *outputs]:
            bound[path] = sha(path)
    return bound


def verify_clean_prefix(prefix, expected, helper):
    """A reuse prefix contains exactly the six checked artifact files.

    In particular, no pre-existing sibling .cache can be consulted through the
    --contracts path. Unexpected entries, including symlinks, are rejected.
    """
    if prefix.is_symlink() or not prefix.is_dir():
        raise RuntimeError('Prepared artifact prefix is not a real directory')
    actual = sorted(path.name for path in prefix.iterdir())
    helper.require_same('clean prepared directory members', sorted(expected), actual)
    for name, digest in expected.items():
        path = prefix / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('Prepared artifact is not a regular file: ' + str(path))
        helper.require_same('clean prepared artifact', digest, sha(path))


def stage_prepared_prefix(original, target, expected, helper):
    """Hardlink verified artifact bytes into a fresh cache-free directory."""
    target.mkdir()
    for name, digest in expected.items():
        helper.require_same('original prepared artifact at staging', digest, sha(original / name))
        os.link(original / name, target / name)
    verify_clean_prefix(target, expected, helper)
    return dict(expected)


def run_worker(command_path, metrics_path, config_path):
    configure(json.loads(Path(config_path).read_text()))
    supervisor = load(SUPERVISOR, 'integration_worker_supervisor')
    command = json.loads(Path(command_path).read_text())
    check_command(command, supervisor)
    # Configure this private imported module instance only. Shared source and
    # the existing full-core supervision policy remain unchanged.
    supervisor.RSS_THRESHOLD = 4 * 1024**3
    supervisor.HOST_MEMORY_FLOOR = 1024**3
    supervisor.DISK_FREE_FLOOR = 1024**3
    supervisor.POLL_SECONDS = 0.05
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    start = time.monotonic()
    code, observation = supervisor.supervised_run(
        command, Path(command_path).parent, Path(str(metrics_path) + '.live.json'))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    if observation['status'] == 'completed' and peak >= supervisor.RSS_THRESHOLD:
        observation.update(status='completed_above_rss_threshold', stop_reason='peak_detected_after_exit')
    data = {'compiler_returncode': code, 'seconds': time.monotonic() - start,
            'peak_child_rss_bytes': peak, 'address_space_limit_bytes': 8 * 1024**3,
            'supervision': observation}
    supervisor.dump(metrics_path, data)
    return code if code is not None and code >= 0 and observation['status'] == 'completed' else 125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-bundle', 'source-root', 'resource-helper', 'logic-receipt', 'work-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--prepared-receipt', type=Path,
                        help='Reuse only accepted interface/contracts stages from this completed attempt')
    parser.add_argument('--step-timeout', type=int, default=480)
    args = parser.parse_args()
    if args.step_timeout < 1:
        raise RuntimeError('Positive timeout required')
    config = {name: str(getattr(args, name).resolve(strict=True))
              for name in ('input_bundle', 'source_root', 'resource_helper', 'logic_receipt')}
    configure(config)
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError('A new output directory is required')
    work.mkdir(mode=0o700, parents=True)
    config_path = work / 'worker-config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    helper = load(HELPER, 'integration_input_helper')
    supervisor = load(SUPERVISOR, 'integration_supervisor')
    prior, prior_hash = supervisor.load_prepared_receipt(PRIOR)
    core = SOURCE / 'rattle/library/core'
    base_core = BASE / 'source/rattle/library/core'
    entries = json.loads((ROOT / 'changed-files.json').read_text())
    changed = {Path(x['logical_path']).relative_to('rattle/library/core').as_posix(): x for x in entries}

    def tree_inputs(root):
        return {name: ({'missing': True} if not (root / name).exists()
                       else helper.tree_fingerprint(root / name))
                for name in ('src', 'specs', 'lemmas', 'proofs')}

    helper.require_same('original core source', prior['dependency_provenance']['core_sources'], tree_inputs(base_core))
    for relative in sorted(set(p.relative_to(core).as_posix() for p in core.rglob('*') if p.is_file())
                           | set(p.relative_to(base_core).as_posix() for p in base_core.rglob('*') if p.is_file())):
        a, b = base_core / relative, core / relative
        if relative in changed:
            item = changed[relative]
            helper.require_same('candidate original ' + relative, item['before_sha256'], sha(a) if a.exists() else None)
            helper.require_same('candidate result ' + relative, item['after_sha256'], sha(b))
        elif a.is_file() and b.is_file():
            helper.require_same('unchanged source ' + relative, sha(a), sha(b))
        else:
            raise RuntimeError('Unexpected file change: ' + relative)

    map_path = ROOT / 'proof-map.json'
    proof_map = json.loads(map_path.read_text())
    if proof_map.get('version') != 1 or proof_map.get('selected_functions') != TARGETS:
        raise RuntimeError('Unexpected proof map')
    proof_entries = []
    seen = set()
    for entry in proof_map['entries']:
        if entry['name'] in seen:
            raise RuntimeError('Duplicate virtual proof path')
        seen.add(entry['name'])
        origin = {'candidate': SOURCE, 'package': ROOT}.get(entry['origin'])
        if origin is None:
            raise RuntimeError('Unknown proof origin')
        path = (origin / entry['relative_path']).resolve(strict=True)
        if not path.is_relative_to(origin):
            raise RuntimeError('Proof path escapes its source root')
        helper.require_same('selected proof source', entry['sha256'], sha(path))
        proof_entries.append((entry['name'], path))
    if len(proof_entries) != 51 or len(proof_map['required_exports']) != 54:
        raise RuntimeError('Incomplete reviewed proof dependency map')

    aliases = json.loads((ROOT / 'stage-receipt.json').read_text())['aliases']
    def alias_inputs():
        values = {}
        for entry in aliases:
            wanted = entry['sha256']
            for key in ('logical_path', 'canonical_path'):
                path = SOURCE / entry[key]
                helper.require_same('candidate source alias', wanted, sha(path))
                values[entry[key]] = sha(path)
        return values

    def fixed():
        return {
            'source_aliases': alias_inputs(),
            'files': {str(p): sha(p) for p in [Path(__file__), ROOT / 'core-gcd.patch',
                      ROOT / 'core-alignment.patch', ROOT / 'aligned-run.patch', ROOT / 'source-change.patch', ROOT / 'candidate.json', ROOT / 'stage-receipt.json',
                      ROOT / 'changed-files.json', map_path, config_path,
                      COMPILER, HELPER, SUPERVISOR, PRIOR, *[p for name, p in proof_entries]]},
            'original_core': tree_inputs(base_core), 'candidate_core': tree_inputs(core),
            'checked_logic': helper.tree_fingerprint(BASE / 'checked_logic'),
        }

    initial = fixed()
    helper.require_same('compiler', prior['compiler_sha256'], sha(COMPILER))
    helper.require_same('input helper', prior['input_fingerprints']['input_helper'], sha(HELPER))
    helper.require_same('logic cache', prior['dependency_provenance']['checked_logic'], initial['checked_logic'])
    logic = helper.make_logic(SOURCE, work)
    manifest_hash = sha(work / 'logic.hashes')
    logic_sources = helper.logic_inputs(logic, work / 'logic.hashes')
    helper.require_same('logic manifest', prior['logic_hashes_sha256'], manifest_hash)
    helper.require_same('logic sources', prior['logic_sources'], logic_sources)
    protected = {}
    commands = {}
    extra_checks = []
    receipt = {'status': 'running', 'scope': 'selected_actual_core_aligned_run_with_fresh_contracts',
               'selected_functions': TARGETS, 'full_core_proved': False,
               'no_callees': False, 'trial': False, 'axioms_added': [], 'unproved_modules_added': [],
               'compiler_native_correctness_proved': False,
               'preparation_receipt_sha256': prior_hash, 'input_fingerprints': initial,
               'logic_hashes_sha256': manifest_hash, 'logic_sources': logic_sources,
               'proof_entry_scope': 'selected aligned_run, its real callees and mandatory core type/ownership laws; unrelated function proof families are not loaded',
               'proof_map_sha256': sha(map_path),
               'configuration': {'interface_depth': 128, 'contracts_depth': 2, 'theorem_depth': 2,
                                 'typing_depth': 128, 'search_depth': 128, 'compiler_threads': 1},
               'resource_limits': {'address_space_limit_bytes': 8 * 1024**3,
                                   'sampled_compiler_rss_threshold_bytes': 4 * 1024**3,
                                   'host_memory_floor_bytes': 1024**3, 'disk_free_floor_bytes': 1024**3,
                                   'poll_seconds': 0.05, 'initial_memory_gate_bytes': 4 * 1024**3,
                                   'compiler_threads': 1, 'rss_is_sampled_not_hard': True},
               'input_binding_scope': 'before/after observations, not immutable snapshots',
               'preparation_reuse': None, 'steps': []}

    def save():
        supervisor.dump(work / 'receipt.json', receipt)

    def check():
        helper.require_same('fixed inputs', initial, fixed())
        helper.require_same('logic manifest', manifest_hash, sha(work / 'logic.hashes'))
        helper.require_same('logic sources', logic_sources, helper.logic_inputs(logic, work / 'logic.hashes'))
        for path, wanted in protected.items():
            helper.require_same('earlier output', wanted, sha(path))
        for path, wanted in commands.items():
            helper.require_same('command', wanted, sha(path))
        for callback in extra_checks:
            callback()

    def step(name, command, outputs):
        check_command(command, supervisor)
        command_path, metrics_path = work / (name + '.command.json'), work / (name + '.metrics.json')
        supervisor.dump(command_path, command)
        commands[command_path] = sha(command_path)
        check()
        preflight = supervisor.system_observation(work)
        if preflight['host_mem_available_bytes'] < 4 * 1024**3 or preflight['disk_available_bytes'] < 1024**3:
            raise RuntimeError('Resource preflight gate not met: ' + str(preflight))
        start = time.monotonic()
        row = {'name': name, 'status': 'running', 'accepted': False, 'command': command,
               'log': name + '.log', 'metrics': str(metrics_path), 'preflight': preflight}
        receipt['steps'].append(row)
        save()
        invocation = [sys.executable, '-B', str(Path(__file__).resolve()), '_worker', str(command_path), str(metrics_path), str(config_path)]
        with (work / row['log']).open('w') as out:
            process = supervisor.launch_worker(invocation, out, 'rlimit-as-supervised')
            timed_out = False
            try:
                code = process.wait(timeout=args.step_timeout)
            except Exception as error:
                if not isinstance(error, __import__('subprocess').TimeoutExpired):
                    supervisor.terminate_supervised_worker(process, None)
                    raise
                timed_out = True
                supervisor.terminate_supervised_worker(process, None)
                code = process.returncode
        check()
        measured = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        row.update(returncode=code, timed_out=timed_out, seconds=round(time.monotonic() - start, 3),
                   measurements=measured, log_sha256=sha(work / row['log']))
        row['accepted'] = (not timed_out and code == 0 and measured.get('compiler_returncode') == 0
                           and measured.get('supervision', {}).get('status') == 'completed'
                           and all(path.is_file() and path.stat().st_size > 0 for path in outputs))
        row['status'] = 'passed' if row['accepted'] else 'failed'
        save()
        print(json.dumps({k: row[k] for k in ('name', 'status', 'returncode', 'seconds')}), flush=True)
        if not row['accepted']:
            raise RuntimeError('Step did not pass: ' + name)
        for path in outputs:
            protected[path] = sha(path)
        row['output_hashes'] = {str(path): protected[path] for path in outputs}
        save()

    save()
    try:
        common = ['--crate-name', 'core', '--library-crates', 'core', '--threads', '1', '--search-depth', '128']
        deps = work / 'core'
        use_logic = [*logic, '--checked-logic', str(BASE / 'checked_logic')]
        if args.prepared_receipt is None:
            deps.mkdir()
            step('core_interface', [str(COMPILER), 'interface', *common, '--max-type-depth', '128',
                  '--output', str(deps / 'core.rti'), '--codegen-output', str(deps / 'core.rtc'), str(core / 'src/lib.rt')],
                 [deps / 'core.rti', deps / 'core.rtc'])
            step('core_contracts', [str(COMPILER), 'contracts', *common, '--max-type-depth', '2',
                  '--output', str(deps / 'core.contracts'), *use_logic, *helper.core_specs(core), str(core / 'src/lib.rt')],
                 [deps / name for name in supervisor.CORE_FILES[2:]])
            # Fresh preparation may also leave a sibling checked cache. Pass
            # only the six successful-stage artifacts to the theorem step.
            prepared_deps = deps
            deps = work / 'theorem_core'
            intended_hashes = {name: protected[prepared_deps / name] for name in supervisor.CORE_FILES}
            clean_hashes = stage_prepared_prefix(prepared_deps, deps, intended_hashes, helper)
            protected.update({deps / name: digest for name, digest in clean_hashes.items()})
            extra_checks.append(lambda: verify_clean_prefix(deps, clean_hashes, helper))
            receipt['fresh_preparation_clean_prefix'] = {
                'source_prefix': str(prepared_deps), 'clean_prefix': str(deps),
                'artifact_hashes': clean_hashes, 'generated_contracts_cache_reused': False,
                'method': 'hardlinks of only the six successful-stage artifacts; exact directory membership and bytes checked before/after',
            }
            check()
            save()
        else:
            previous_path = args.prepared_receipt.resolve(strict=True)
            previous_root = previous_path.parent
            previous_bytes = previous_path.read_bytes()
            previous_hash = hashlib.sha256(previous_bytes).hexdigest()
            previous = json.loads(previous_bytes)
            if previous.get('scope') != 'selected_actual_core_aligned_run_with_fresh_contracts':
                raise RuntimeError('Wrong preparation scope')
            helper.require_same('previous preparation compiler configuration', receipt['configuration'], previous.get('configuration'))
            helper.require_same('previous logic preparation receipt', prior_hash, previous.get('preparation_receipt_sha256'))
            helper.require_same('previous logic manifest', manifest_hash, previous.get('logic_hashes_sha256'))
            helper.require_same('previous logic sources', logic_sources, previous.get('logic_sources'))
            old_inputs = previous['input_fingerprints']
            for key in ('original_core', 'candidate_core', 'source_aliases', 'checked_logic'):
                helper.require_same('previous preparation ' + key, initial[key], old_inputs[key])
            # Original proof/runner files are historical evidence and remain
            # untouched. Newly supplied proof files have their own fresh binding.
            for path, wanted in old_inputs['files'].items():
                helper.require_same('original preparation input', wanted, sha(path))
                protected[Path(path)] = wanted
            protected[previous_path] = previous_hash
            old_logic = [part.replace(str(work), str(previous_root)) for part in use_logic]
            previous_deps = previous_root / 'core'
            expected = [
                ('core_interface', [str(COMPILER), 'interface', *common, '--max-type-depth', '128',
                 '--output', str(previous_deps / 'core.rti'), '--codegen-output', str(previous_deps / 'core.rtc'), str(core / 'src/lib.rt')],
                 [previous_deps / 'core.rti', previous_deps / 'core.rtc']),
                ('core_contracts', [str(COMPILER), 'contracts', *common, '--max-type-depth', '2',
                 '--output', str(previous_deps / 'core.contracts'), *old_logic, *helper.core_specs(core), str(core / 'src/lib.rt')],
                 [previous_deps / name for name in supervisor.CORE_FILES[2:]]),
            ]
            protected.update(validate_prepared_steps(previous, previous_root, expected, helper))
            # Keep original paths exclusively for historical command validation.
            # The actual theorem reads a new directory containing no old cache.
            intended_hashes = {name: protected[previous_deps / name] for name in supervisor.CORE_FILES}
            clean_hashes = stage_prepared_prefix(previous_deps, deps, intended_hashes, helper)
            protected.update({deps / name: digest for name, digest in clean_hashes.items()})
            extra_checks.append(lambda: verify_clean_prefix(deps, clean_hashes, helper))
            old_manifest = previous_root / 'logic.hashes'
            helper.require_same('previous saved logic manifest', manifest_hash, sha(old_manifest))
            helper.require_same('previous generated logic sources', logic_sources,
                                helper.logic_inputs(old_logic, old_manifest))
            extra_checks.append(lambda: helper.require_same('previous generated logic sources', logic_sources,
                                                            helper.logic_inputs(old_logic, old_manifest)))
            protected[old_manifest] = manifest_hash
            receipt['preparation_reuse'] = {
                'receipt_path': str(previous_path), 'receipt_sha256': previous_hash,
                'previous_overall_status': previous['status'],
                'previous_theorem_status': next((s['status'] for s in previous['steps'] if s['name'] == 'aligned_run_theorem'), None),
                'reused_steps': ['core_interface', 'core_contracts'],
                'previous_theorem_reused': False, 'theorem_cache_reused': False,
                'prepared_artifact_hashes': {str(previous_deps / n): clean_hashes[n] for n in supervisor.CORE_FILES},
                'clean_prefix': str(deps), 'clean_prefix_artifact_hashes': clean_hashes,
                'clean_prefix_method': 'hardlinks of only the six verified artifacts; exact directory membership and bytes checked before/after',
                'existing_contracts_cache_reused': False,
                'binding_scope': 'successful preparation steps only; prior theorem success is neither required nor asserted',
            }
            check()
            save()
        proofs = []
        for name, path in proof_entries:
            proofs.extend(['--antt', name + '=' + str(path)])
        theorem, typing = work / 'aligned_run.theorem', work / 'aligned_run.typing'
        step('aligned_run_theorem', [str(COMPILER), 'theorem', *common, '--max-type-depth', '2', *use_logic,
              '--contracts', str(deps / 'core.contracts'), '--only', TARGETS[0], '--output', str(theorem),
              *proofs, str(core / 'src/lib.rt')], [theorem])
        step('aligned_run_typing', [str(COMPILER), 'typing', *common, '--max-type-depth', '128', *use_logic,
              '--output', str(typing), str(theorem)], [typing])
        check()
        receipt.update(status='passed', proof_inputs_unchanged=True,
                       output_hashes={str(k): v for k, v in protected.items()})
        save()
    except BaseException as error:
        receipt.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        save()
        raise


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '_worker':
        raise SystemExit(run_worker(sys.argv[2], sys.argv[3], sys.argv[4]))
    main()
