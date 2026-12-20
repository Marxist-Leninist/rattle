#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Conditional refinements of exact installed glibc machine-code paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from elf import ELF, require
from machine import build_problem, decode, both

PINS = {
    'monitor.elf': '8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131',
    'libc.elf': '097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514',
    'loader.elf': 'bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64',
}
SOLVER_PIN = 'c05be002097e2f2106efeeac03e58032e3f5cca10104f95d7a0ddc0bd3f907cb'
BUILD_ID = '36332baa6d9a6dea0fc8a69c4fabb902da2741ed'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def record(raw):
    return {'sha256': digest(raw), 'size_bytes': len(raw)}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


class BoundFiles:
    """Observed path/target/byte bindings, not an immutable execution snapshot."""
    def __init__(self, paths):
        self.paths = {label: Path(path).absolute() for label, path in paths.items()}
        self.bytes = {label: path.read_bytes() for label, path in self.paths.items()}
        self.before = {label: {**record(self.bytes[label]), 'resolved_path': str(path.resolve(strict=True))}
                       for label, path in self.paths.items()}
        self.verify()

    def verify(self):
        for label, path in self.paths.items():
            current = {**record(path.read_bytes()), 'resolved_path': str(path.resolve(strict=True))}
            require(current == self.before[label], 'Bound input changed: '+label)

    def public(self):
        return {label: {k: v for k, v in item.items() if k != 'resolved_path'}
                for label, item in self.before.items()}


def validate_pins(raw):
    # This check deliberately precedes ELF parsing and function extraction.
    for name, expected in PINS.items():
        require(digest(raw[name]) == expected, 'Full-file pin mismatch: '+name)


def validate_capture(raw, capture):
    require(capture['schema'] == 'rattle-libc-installed-input-capture-v1' and
            capture['status'] == 'passed' and capture['input_bytes_unchanged_before_after'] is True and
            capture['libc_build_id'] == BUILD_ID and capture['monitor_needed'] == ['libc.so.6'] and
            capture['relocated_addresses_recorded'] is False and
            capture['target_outputs_assumed_or_tested'] is False,
            'Unexpected capture scope or binding')
    require(capture['loader_environment'] == {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'} and
            capture['system_preload_absent_or_empty'] is True,
            'Capture does not record the reviewed loader environment')
    for name in PINS:
        supplied = capture['inputs'][name.removesuffix('.elf')]
        require({k: supplied[k] for k in ('sha256', 'size_bytes')} == record(raw[name]),
                'Capture names a different installed input')
    resolved = capture['loader_resolved_files']
    require(len(resolved) == 2, 'Capture has unreviewed loader resolution')
    libc = [r for r in resolved if r['name'] == 'libc.so.6']
    loader = [r for r in resolved if r['name'] == capture['inputs']['loader']['path']]
    require(len(libc) == len(loader) == 1 and
            {k: libc[0][k] for k in ('sha256', 'size_bytes')} == record(raw['libc.elf']) and
            {k: loader[0][k] for k in ('sha256', 'size_bytes')} == record(raw['loader.elf']),
            'Capture loader resolution differs from pinned files')
    require(capture['loader_command'] == [capture['inputs']['loader']['path'], '--list',
                                          capture['inputs']['monitor']['path']],
            'Capture loader command differs')
    require(capture['live_monitor_binding_observed'] == bool(capture['live_matching_monitors']),
            'Inconsistent live-map observation record')


def extract(raw):
    validate_pins(raw)
    lib, monitor = ELF(raw['libc.elf']), ELF(raw['monitor.elf'])
    require(monitor.needed() == ['libc.so.6'], 'Unexpected monitor DT_NEEDED')
    functions, public, imports = {}, {}, {}
    for name in ('__errno_location', 'waitpid', 'wait4'):
        symbol, code = lib.function(name)
        require(symbol['version'] == 'GLIBC_2.2.5' and not symbol['version_hidden'],
                'Unexpected selected libc symbol version')
        functions[name] = {'address': symbol['value'], 'code': code}
        public[name] = {'version': symbol['version'], 'size_bytes': len(code),
                        'bytes_hex': code.hex(), 'sha256': digest(code),
                        'elf_symbol_value': symbol['value']}
    alias, alias_code = lib.function('__waitpid')
    require(alias['value'] == functions['waitpid']['address'] and alias_code == functions['waitpid']['code'],
            'waitpid alias differs')
    for name in ('__errno_location', 'waitpid'):
        imported, slot = monitor.imported_function(name)
        require(imported['version'] == {'file': 'libc.so.6', 'name': 'GLIBC_2.2.5'},
                'Monitor import version differs from selected libc export')
        imports[name] = {'version': imported['version'], 'jump_slot_elf_vaddr': slot,
                         'binding_scope': 'Static dynamic-table metadata, not observed live GOT contents'}
    errno = functions['__errno_location']
    load = decode(errno['code'], 4)
    require(load[:3] == ('load_rip', 7, 'rax'), 'Errno accessor does not load its expected TLS offset')
    tls = lib.tls_reference(errno['address']+4+load[1]+load[3])
    require(tls['symbol']['version'] == 'GLIBC_PRIVATE', 'Unexpected errno TLS version')
    # Independently bind the wait4 error path's TLS load to the same loader relocation.
    wait = functions['wait4']
    error_load = decode(wait['code'], 0x70)
    require(error_load[:3] == ('load_rip', 7, 'rdx'), 'Unexpected wait4 error TLS load')
    error_tls = lib.tls_reference(wait['address']+0x70+error_load[1]+error_load[3])
    require(error_tls == tls, 'wait4 error path refers to a different TLS object')
    single = lib.symbol('__libc_single_threaded')
    require(single['type'] == 1 and single['size'] == 1 and single['visibility'] == 0 and
            single['version'] == 'GLIBC_2.32', 'Unexpected single-thread flag symbol')
    require(any(p[1] == 6 and p[3] <= single['value'] < p[3]+p[6] for p in lib.loads),
            'Single-thread flag is not in writable mapped data')
    cmp = decode(wait['code'], 4)
    require(cmp[0] == 'cmp8_rip' and cmp[3] == 0 and
            wait['address']+4+cmp[1]+cmp[2] == single['value'],
            'wait4 guard is not the selected single-thread flag')
    metadata = {'tls_slot': tls['slot_elf_vaddr'], 'tls_symbol_offset': tls['tls_symbol_offset'],
                'single_threaded': single['value']}
    return functions, metadata, {'functions': public, 'monitor_imports': imports,
                                 'tls': tls, 'single_threaded_symbol': single}


def limited_solver():
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    os.nice(10)


def solve(solver, path, text, expected, binding):
    path.write_text(text)
    input_hash = digest(path.read_bytes())
    binding.verify()
    started = time.monotonic()
    # A bare CLI name must not be searched through PATH after hashing ./name.
    # Use the exact absolute path whose target and bytes BoundFiles recorded.
    executable = binding.paths['solver']
    result = subprocess.run([str(executable), '-T:15', '-smt2', str(path)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=20, check=False, preexec_fn=limited_solver)
    elapsed = time.monotonic()-started
    binding.verify()
    require(digest(path.read_bytes()) == input_hash, 'Generated SMT input changed: '+path.name)
    path.with_suffix('.stdout').write_text(result.stdout)
    path.with_suffix('.stderr').write_text(result.stderr)
    tokens = result.stdout.split()
    status = tokens[0] if tokens else 'no-result'
    item = {'query': path.name, 'query_sha256': input_hash, 'expected': expected,
            'observed': status, 'exit_code': result.returncode, 'elapsed_seconds': elapsed,
            'stdout_sha256': digest(result.stdout.encode()), 'stderr_sha256': digest(result.stderr.encode())}
    require(result.returncode == 0 and status == expected and not result.stderr and
            '(error' not in result.stdout, 'SMT check failed: '+path.name+' '+status)
    return item


def mutated(functions, function, offset, replacement, expected):
    result = {name: dict(item) for name, item in functions.items()}
    code = result[function]['code']
    require(code[offset:offset+len(expected)] == expected, 'Negative mutation no longer matches source')
    result[function]['code'] = code[:offset]+replacement+code[offset+len(expected):]
    return result


def semantic_controls(functions):
    controls = [
        ('errno_subtracts_thread_pointer', 'errno', '__errno_location', 13, b'\x2b', b'\x03'),
        ('errno_wrong_tcb_displacement', 'errno', '__errno_location', 16, b'\x08', b'\x00'),
        ('errno_takes_slot_address', 'errno', '__errno_location', 5, b'\x8d', b'\x8b'),
        ('errno_overwrites_tcb_memory', 'errno', '__errno_location', 13, b'\x89', b'\x03'),
        ('errno_pops_extra_stack_word', 'errno', '__errno_location', 20, b'\xc2\x08\x00', b'\xc3'),
        ('waitpid_clears_wrong_argument', 'tail', 'waitpid', 5, b'\xd2', b'\xc9'),
        ('waitpid_jumps_one_byte_late', 'tail', 'waitpid', 7, b'\xa6', b'\xa5'),
        ('wait4_wrong_syscall_number', 'wait4', 'wait4', 17, b'\x3c', b'\x3d'),
        ('wait4_wrong_error_threshold', 'wait4', 'wait4', 25, b'\x01', b'\x00'),
        ('wait4_wrong_errno_negation', 'wait4', 'wait4', 120, b'\xd0', b'\xd8'),
        ('wait4_writes_errno_to_wrong_base', 'wait4', 'wait4', 123, b'\x06', b'\x02'),
        ('wait4_reverses_single_thread_guard', 'wait4', 'wait4', 14, b'\x75', b'\x74'),
    ]
    return [(name, mode, mutated(functions, function, offset, replacement, expected),
             {'function': function, 'offset': offset, 'old_hex': expected.hex(), 'new_hex': replacement.hex()})
            for name, mode, function, offset, replacement, expected in controls]


def structural_controls(raw, functions):
    """Changed TU/ELF surroundings cannot pass by keeping function bodies equal."""
    controls = []
    outside = dict(raw)
    outside['libc.elf'] += b'changed outside all selected functions'
    controls.append(('whole_libc_extra_bytes', outside))
    lib = ELF(raw['libc.elf'])
    symbol = lib.symbol('__errno_location')
    symtab = next(s for s in lib.sections if s[1] == 11)
    altered = bytearray(raw['libc.elf'])
    altered[symtab[4]+symbol['index']*24+16] ^= 1  # st_size, outside function code
    controls.append(('function_signature_metadata', {**raw, 'libc.elf': bytes(altered)}))
    altered = bytearray(raw['libc.elf'])
    # Mutate the actual loader RELA record addend for errno while preserving code.
    rel_addr, rel_size = lib.tag(7), lib.tag(8)
    slot = lib.tls_reference(functions['__errno_location']['address']+11+
                             decode(functions['__errno_location']['code'], 4)[3])['slot_elf_vaddr']
    from struct import unpack_from
    for offset in range(lib.file_offset(rel_addr, rel_size), lib.file_offset(rel_addr, rel_size)+rel_size, 24):
        if unpack_from('<Q', altered, offset)[0] == slot:
            altered[offset+16] ^= 1
            break
    else:
        raise ValueError('Could not find TLS relocation for structural control')
    controls.append(('tls_relocation_metadata', {**raw, 'libc.elf': bytes(altered)}))
    results = []
    for name, changed in controls:
        for function in functions.values():
            address, code = function['address'], function['code']
            off = lib.file_offset(address, len(code))
            require(changed['libc.elf'][off:off+len(code)] == code, 'Control changed selected code bytes')
        try:
            extract(changed)
        except ValueError as exc:
            require(str(exc) == 'Full-file pin mismatch: libc.elf', 'Control failed at an unexpected gate')
            results.append({'name': name, 'status': 'rejected_before_extraction',
                            'selected_function_bytes_unchanged': True, 'diagnostic': str(exc)})
        else:
            raise ValueError('Changed full ELF was accepted')
    try:
        decode(b'\x0f\x0b', 0)  # UD2 has no normal execution in this model.
    except ValueError:
        results.append({'name': 'unsupported_instruction', 'status': 'rejected_by_decoder'})
    else:
        raise ValueError('Unsupported instruction accepted')
    return results


def run(args):
    out = args.out.absolute()
    require(not out.exists(), 'Output directory must be fresh')
    out.mkdir(parents=True)
    receipt = {'schema': 'rattle-libc-selected-machine-refinement-v1', 'status': 'running',
               'scope': 'Pinned selected glibc machine paths under explicit external and machine premises',
               'whole_libc_proved': False, 'general_c_compiler_proved': False,
               'whole_native_verdict': False, 'live_relocated_addresses_recorded': False}
    try:
        script_root = Path(__file__).resolve().parent
        input_paths = {name: args.inputs/name for name in (*PINS, 'capture.json', 'input-manifest.json')}
        input_paths.update({'script/'+name: script_root/name for name in ('check.py', 'elf.py', 'machine.py', 'capture.py')})
        input_paths['solver'] = args.solver
        binding = BoundFiles(input_paths)
        raw = binding.bytes
        validate_pins(raw)
        require(digest(raw['solver']) == SOLVER_PIN, 'Unexpected solver binary')
        manifest, capture = json.loads(raw['input-manifest.json']), json.loads(raw['capture.json'])
        require(set(manifest) == {'capture.json', *PINS}, 'Capture manifest membership differs')
        for name in manifest:
            require(manifest[name] == record(raw[name]), 'Capture manifest input mismatch: '+name)
        validate_capture(raw, capture)
        functions, metadata, selected = extract(raw)
        receipt.update(input_bindings=binding.public(), selected=selected,
                       installed_libc={'version': capture['libc_version'], 'package': capture['libc_package'],
                                       'build_id': capture['libc_build_id']},
                       binding_observation={'loader_resolution_observed': True,
                                            'live_monitor_binding_observed': capture['live_monitor_binding_observed'],
                                            'scope': 'Captured clean-environment loader resolution, not a loader proof or current live GOT binding'},
                       resource_limits={'solver_address_space_bytes': 1 << 30, 'solver_cpu_seconds': 20,
                                        'solver_wall_timeout_seconds': 20, 'solver_processes_at_once': 1},
                       trust_limits=['Rejecting Python ELF/ISA validator and SMT solver are trusted.',
                                     'Normally completing user-mode instructions, valid stable mappings, compatible CET, and no asynchronous interference.',
                                     'Loader applies the selected TPOFF64 relocation; FS:0 is the thread self pointer; errno is that module TLS object.',
                                     'wait4 syscall path assumes the selected __libc_single_threaded byte is nonzero.',
                                     'Syscall returns normally with arbitrary RAX and arbitrary memory except the return stack word and TLS relocation slot; preserves GPRs other than RAX/RCX/R11 and FS base.',
                                     'Linux process-wait semantics, cancellation, scheduler, signal handlers, loader execution, general C compilation, and whole-native composition are not proved.',
                                     'Before/after source and tool fingerprints are observations, not immutable execution snapshots.'])
        dump(out/'receipt.json', receipt)
        checks, coverage = [], []
        for mode in ('errno', 'tail', 'wait4', 'waitpid'):
            f, violation, paths = build_problem(functions, metadata, mode)
            dump(out/(mode+'.paths.json'), paths)
            checks.append(solve(args.solver, out/(mode+'.precondition.smt2'), f.query(), 'sat', binding))
            checks.append(solve(args.solver, out/(mode+'.refinement.smt2'), f.query(violation), 'unsat', binding))
            for path in paths:
                expected = 'unsat' if path['kind'] == 'rejected' else 'sat'
                item = solve(args.solver, out/(mode+'.path%d.smt2' % path['index']),
                             f.query(path['condition']), expected, binding)
                item.update(mode=mode, terminal_kind=path['kind'])
                coverage.append(item)
        negatives = []
        for name, mode, changed, mutation in semantic_controls(functions):
            f, violation, paths = build_problem(changed, metadata, mode)
            item = solve(args.solver, out/('negative.'+name+'.smt2'), f.query(violation, model=True), 'sat', binding)
            item.update(name=name, mutation=mutation, scope='Private counterexample control; production full-file pin is not bypassable')
            negatives.append(item)
        structural = structural_controls(raw, functions)
        binding.verify()
        # Revalidate original whole-file pins before success, not only extracted bodies.
        validate_pins({name: input_paths[name].read_bytes() for name in PINS})
        for item in checks+coverage+negatives:
            require(digest((out/item['query']).read_bytes()) == item['query_sha256'],
                    'Generated proof input changed before final verdict')
        receipt.update(status='passed', positive_checks=checks, branch_coverage=coverage,
                       semantic_negative_controls=negatives, structural_negative_controls=structural,
                       generated_queries_bound_before_after_and_at_success=True,
                       inputs_and_tools_unchanged_before_after=True,
                       solver_children_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
        dump(out/'receipt.json', receipt)
        print(json.dumps({'status': 'passed', 'receipt': str(out/'receipt.json'),
                          'positive_queries': len(checks), 'coverage_queries': len(coverage),
                          'semantic_negatives': len(negatives), 'structural_negatives': len(structural)}))
    except BaseException as exc:
        receipt.update(status='failed', error=type(exc).__name__+': '+str(exc))
        dump(out/'receipt.json', receipt)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--solver', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
