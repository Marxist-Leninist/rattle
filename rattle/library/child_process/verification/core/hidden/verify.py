#!/usr/bin/env python3
"""Selected actual-core address_of_hidden proof using bound prepared contracts.

Core source and dependencies stay read-only. Every attempt uses a fresh proof
overlay and output directory, with no old theorem-cache reuse.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.dont_write_bytecode = True
TARGET = 'object-unproved-address_of_hidden'
CORE_FILES = ('core.rti', 'core.rtc', 'core.contracts', 'core.contracts.below',
              'core.contracts.layouts', 'core.contracts.records')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def valid_command(command, compiler, supervisor, dependency=False):
    if command[0] != str(compiler):
        raise RuntimeError('Wrong compiler executable')
    if command[1] not in (('interface', 'contracts') if dependency else ('theorem', 'typing')):
        raise RuntimeError('Unexpected compiler action')
    forbidden = supervisor.FORBIDDEN - {'--only'}
    if any(arg.split('=', 1)[0] in forbidden for arg in command):
        raise RuntimeError('Forbidden weakening flag')
    for flag, expected in (('--threads', '1'), ('--crate-name', 'core'),
                           ('--library-crates', 'core'), ('--search-depth', '128')):
        if supervisor.option(command, flag) != expected:
            raise RuntimeError('Unexpected command option: '+flag)
    if command[1] == 'theorem':
        if supervisor.option(command, '--only') != TARGET:
            raise RuntimeError('Wrong selected function')
    elif any(arg.split('=', 1)[0] == '--only' for arg in command):
        raise RuntimeError('Selection only belongs to the theorem step')


def worker(command_path, metrics_path, config_path):
    config = json.loads(Path(config_path).read_text())
    compiler = Path(config['input_bundle'])/'toolchain/compiler'
    supervisor = load(Path(config['resource_helper']), 'hidden_worker_supervisor')
    command = json.loads(Path(command_path).read_text())
    valid_command(command, compiler, supervisor)
    supervisor.RSS_THRESHOLD = 4*1024**3
    supervisor.HOST_MEMORY_FLOOR = 1024**3
    supervisor.DISK_FREE_FLOOR = 1024**3
    supervisor.POLL_SECONDS = 0.05
    resource.setrlimit(resource.RLIMIT_AS, (8*1024**3, 8*1024**3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    start = time.monotonic()
    code, observed = supervisor.supervised_run(
        command, Path(command_path).parent, Path(str(metrics_path)+'.live.json'))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    if observed['status'] == 'completed' and peak >= supervisor.RSS_THRESHOLD:
        observed.update(status='completed_above_rss_threshold', stop_reason='peak_detected_after_exit')
    dump(Path(metrics_path), {'compiler_returncode': code, 'seconds': time.monotonic()-start,
                             'peak_child_rss_bytes': peak, 'address_space_limit_bytes': 8*1024**3,
                             'supervision': observed})
    return code if code is not None and code >= 0 and observed['status'] == 'completed' else 125


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input-bundle', 'source-root', 'resource-helper', 'dependency-receipt',
                 'prepared-core', 'proof-package', 'work-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--step-timeout', type=int, default=480)
    args = p.parse_args()
    if args.step_timeout < 1:
        raise RuntimeError('A positive timeout is required')
    config = {name: str(getattr(args, name).resolve(strict=True)) for name in
              ('input_bundle', 'source_root', 'resource_helper', 'dependency_receipt',
               'prepared_core', 'proof_package')}
    base, source, helper_path, receipt_path, prepared, package = (
        Path(config[name]) for name in ('input_bundle', 'source_root', 'resource_helper',
                                       'dependency_receipt', 'prepared_core', 'proof_package'))
    compiler = base/'toolchain/compiler'
    input_helper_path = base/'verification/rattle_lifecycle/verify.py'
    helper = load(input_helper_path, 'hidden_input_helper')
    supervisor = load(helper_path, 'hidden_supervisor')
    prior = json.loads(receipt_path.read_text())
    if (prior.get('status') != 'passed' or prior.get('proof_inputs_unchanged') is not True
            or prior.get('scope') != 'selected_actual_core_greatest_divisor_with_fresh_contracts'
            or prior.get('axioms_added') != [] or prior.get('unproved_modules_added') != []
            or prior.get('trial') is not False or prior.get('no_callees') is not False):
        raise RuntimeError('A successful reviewed dependency receipt is required')
    source_root = source/'rattle/library/core'
    wanted_artifacts = {}
    for step, name, depth, names in zip(prior['steps'][:2], ('core_interface', 'core_contracts'),
                                      (128, 2), (CORE_FILES[:2], CORE_FILES[2:])):
        if (step.get('name') != name or step.get('status') != 'passed'
                or step.get('accepted') is not True or step.get('returncode') != 0
                or step.get('timed_out') is not False
                or step.get('measurements', {}).get('compiler_returncode') != 0
                or step.get('measurements', {}).get('supervision', {}).get('status') != 'completed'):
            raise RuntimeError('Dependency step did not pass: '+name)
        command = step['command']
        valid_command(command, compiler, supervisor, dependency=True)
        if supervisor.option(command, '--max-type-depth') != str(depth):
            raise RuntimeError('Dependency depth differs')
        if command[-1] != str(source_root/'src/lib.rt'):
            raise RuntimeError('Dependency names a different source root')
        if set(step.get('output_hashes', {})) != {str(prepared/n) for n in names}:
            raise RuntimeError('Prepared artifacts differ from their receipt')
        wanted_artifacts.update(step['output_hashes'])
    if len(wanted_artifacts) != 6:
        raise RuntimeError('Incomplete core dependency outputs')
    mapping_path = package/'proof-map.json'
    mapping = json.loads(mapping_path.read_text())
    if (mapping.get('version') != 1 or mapping.get('selected_function') != TARGET
            or len(mapping.get('entries', [])) != 30 or len(mapping.get('required_exports', [])) != 39):
        raise RuntimeError('Unexpected focused proof map')
    proof_entries, seen = [], set()
    for entry in mapping['entries']:
        origin = {'candidate': source, 'package': package}.get(entry['origin'])
        if origin is None or entry['name'] in seen:
            raise RuntimeError('Invalid proof origin or duplicate virtual path')
        path = (origin/entry['relative_path']).resolve(strict=True)
        if not path.is_relative_to(origin):
            raise RuntimeError('Proof entry escapes its root')
        helper.require_same('proof entry '+entry['name'], entry['sha256'], sha(path))
        proof_entries.append((entry['name'], path))
        seen.add(entry['name'])
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError('A fresh output directory is required')
    work.mkdir(parents=True, mode=0o700)
    config_path = work/'worker-config.json'
    dump(config_path, config)

    def tree_inputs(root):
        return {name: ({'missing': True} if not (root/name).exists() else helper.tree_fingerprint(root/name))
                for name in ('src', 'specs', 'lemmas', 'proofs')}

    def fixed():
        previous = prior['input_fingerprints']
        result = {
            'previous_fixed_files': {path: sha(path) for path in previous['files']},
            'original_core': tree_inputs(base/'source/rattle/library/core'),
            'candidate_core': tree_inputs(source_root),
            'checked_logic': helper.tree_fingerprint(base/'checked_logic'),
            'core_artifacts': {path: sha(path) for path in wanted_artifacts},
            'new_files': {str(path): sha(path) for path in
                          [Path(__file__).resolve(), receipt_path, mapping_path, config_path,
                           helper_path, input_helper_path, compiler]},
            'proof_entries': {name: sha(path) for name, path in proof_entries},
        }
        helper.require_same('all prior fixed input files', previous['files'], result['previous_fixed_files'])
        for key in ('original_core', 'candidate_core', 'checked_logic'):
            helper.require_same('prior '+key, previous[key], result[key])
        helper.require_same('prepared core artifacts', wanted_artifacts, result['core_artifacts'])
        helper.require_same('proof map entries', {e['name']: e['sha256'] for e in mapping['entries']},
                            result['proof_entries'])
        return result

    initial = fixed()
    # Only the six checked artifacts are visible at this dependency prefix;
    # no old adjacent compiler cache is exposed at it.
    deps = work/'dependencies'
    deps.mkdir()
    links = {}
    for name in CORE_FILES:
        path = deps/name
        path.symlink_to(prepared/name)
        links[str(path)] = str(path.resolve(strict=True))
    logic = helper.make_logic(source, work)
    logic_hash = sha(work/'logic.hashes')
    logic_sources = helper.logic_inputs(logic, work/'logic.hashes')
    helper.require_same('prepared logic manifest', prior['logic_hashes_sha256'], logic_hash)
    helper.require_same('prepared logic sources', prior['logic_sources'], logic_sources)
    receipt = {'status': 'running', 'scope': 'selected_actual_core_address_of_hidden_with_mandatory_core_laws',
               'selected_function': TARGET, 'full_core_proved': False, 'trial': False, 'no_callees': False,
               'axioms_added': [], 'unproved_modules_added': [], 'old_theorem_cache_reused': False,
               'new_contracts_execution_claimed': False, 'dependency_receipt_sha256': sha(receipt_path),
               'input_fingerprints': initial, 'logic_hashes_sha256': logic_hash,
               'logic_sources': logic_sources, 'proof_mapping': mapping, 'dependency_links': links,
               'configuration': {'theorem_depth': 2, 'typing_depth': 128, 'search_depth': 128,
                                 'compiler_threads': 1}, 'steps': []}
    protected, commands = {}, {}

    def save():
        dump(work/'receipt.json', receipt)

    def unchanged():
        helper.require_same('all fixed proof inputs', initial, fixed())
        helper.require_same('artifact symlink targets', links,
                            {path: str(Path(path).resolve(strict=True)) for path in links})
        helper.require_same('logic manifest', logic_hash, sha(work/'logic.hashes'))
        helper.require_same('logic sources', logic_sources, helper.logic_inputs(logic, work/'logic.hashes'))
        for path, wanted in {**protected, **commands}.items():
            helper.require_same('generated command/output', wanted, sha(path))

    def step(name, command, output):
        valid_command(command, compiler, supervisor)
        command_path, metrics_path = work/(name+'.command.json'), work/(name+'.metrics.json')
        dump(command_path, command)
        commands[command_path] = sha(command_path)
        unchanged()
        start = time.monotonic()
        row = {'name': name, 'status': 'running', 'accepted': False, 'command': command, 'log': name+'.log'}
        receipt['steps'].append(row)
        save()
        invocation = [sys.executable, '-B', str(Path(__file__).resolve()), '_worker',
                      str(command_path), str(metrics_path), str(config_path)]
        with (work/row['log']).open('w') as stream:
            process = supervisor.launch_worker(invocation, stream, 'rlimit-as-supervised')
            timed_out = False
            try:
                code = process.wait(timeout=args.step_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                supervisor.terminate_supervised_worker(process, None)
                code = process.returncode
            except BaseException:
                supervisor.terminate_supervised_worker(process, None)
                raise
        unchanged()
        measured = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        accepted = (not timed_out and code == 0 and measured.get('compiler_returncode') == 0
                    and measured.get('supervision', {}).get('status') == 'completed'
                    and output.is_file() and output.stat().st_size > 0)
        row.update(status='passed' if accepted else 'failed', accepted=accepted, returncode=code,
                   timed_out=timed_out, seconds=round(time.monotonic()-start, 3), measurements=measured,
                   log_sha256=sha(work/row['log']))
        save()
        print(json.dumps({k:row[k] for k in ('name','status','returncode','seconds')}), flush=True)
        if not accepted:
            raise RuntimeError('Selected proof did not pass: '+name)
        protected[output] = sha(output)
        row['output_hashes'] = {str(output): protected[output]}
        save()

    save()
    try:
        common = ['--crate-name','core','--library-crates','core','--threads','1','--search-depth','128']
        use_logic = [*logic, '--checked-logic', str(base/'checked_logic')]
        proofs = []
        for name, path in proof_entries:
            proofs.extend(['--antt', name+'='+str(path)])
        theorem, typing = work/'hidden.theorem', work/'hidden.typing'
        step('hidden_theorem', [str(compiler),'theorem',*common,'--max-type-depth','2',*use_logic,
              '--contracts',str(deps/'core.contracts'),'--only',TARGET,'--output',str(theorem),
              *proofs,str(source_root/'src/lib.rt')], theorem)
        step('hidden_typing', [str(compiler),'typing',*common,'--max-type-depth','128',*use_logic,
              '--output',str(typing),str(theorem)], typing)
        unchanged()
        receipt.update(status='passed', proof_inputs_unchanged=True,
                       output_hashes={str(k):v for k,v in protected.items()})
        save()
    except BaseException as error:
        receipt.update(status='failed', error=type(error).__name__+': '+str(error))
        save()
        raise


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '_worker':
        raise SystemExit(worker(sys.argv[2], sys.argv[3], sys.argv[4]))
    main()
