# SPDX-License-Identifier: Apache-2.0
"""Capture pinned installed libc inputs and address-free loader observations."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile

EXPECTED = {
    'monitor': '8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131',
    'libc': '097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514',
    'loader': 'bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--monitor', type=Path, default=Path('/opt/sg-private/rattle-runtime-20261219/rattle-monitor'))
    p.add_argument('--libc', type=Path, default=Path('/lib/x86_64-linux-gnu/libc.so.6'))
    p.add_argument('--loader', type=Path, default=Path('/lib64/ld-linux-x86-64.so.2'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    before = {}
    snapshots = {}
    for key in EXPECTED:
        source = getattr(args, key)
        data = source.read_bytes()
        if sha(data) != EXPECTED[key]:
            raise ValueError('Unreviewed installed ' + key)
        before[key] = {'path': str(source), 'resolved_path': str(source.resolve()),
                       'sha256': sha(data), 'size_bytes': len(data)}
        snapshots[key] = data
        (args.out / (key + '.elf')).write_bytes(data)

    preload = Path('/etc/ld.so.preload')
    preload_data = preload.read_bytes() if preload.exists() else b''
    if preload_data.strip():
        raise ValueError('System-wide preload requires a separate reviewed capture')
    environment = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}
    command = [str(args.loader), '--list', str(args.monitor)]
    result = subprocess.run(command, env=environment, text=True, capture_output=True, check=True)
    resolved = []
    virtual = []
    for line in result.stdout.splitlines():
        if '=>' in line:
            left, right = line.split('=>', 1)
            name, path = left.strip(), right.strip().split()[0]
        else:
            fields = line.strip().split()
            if not fields:
                continue
            name = fields[0]
            if not name.startswith('/'):
                if name != 'linux-vdso.so.1':
                    raise ValueError('Unrecognized loader dependency output')
                virtual.append(name)
                continue
            path = name
        file = Path(path)
        data = file.read_bytes()
        resolved.append({'name': name, 'path': path, 'resolved_path': str(file.resolve()),
                         'sha256': sha(data), 'size_bytes': len(data)})
    selected = [x for x in resolved if x['name'] == 'libc.so.6']
    if len(selected) != 1 or selected[0]['sha256'] != EXPECTED['libc']:
        raise ValueError('Monitor loader resolution does not select the pinned libc')
    dynamic = subprocess.check_output(['readelf', '--wide', '--dynamic', str(args.monitor)], text=True)
    needed = re.findall(r'Shared library: \[([^]]+)\]', dynamic)
    notes = subprocess.check_output(['readelf', '--notes', str(args.libc)], text=True)
    build_ids = re.findall(r'Build ID:\s*([0-9a-f]+)', notes)
    if build_ids != ['36332baa6d9a6dea0fc8a69c4fabb902da2741ed']:
        raise ValueError('Unexpected pinned libc build ID')

    live = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            executable = Path(os.readlink(proc / 'exe'))
            if executable.resolve() != args.monitor.resolve():
                continue
            mapped = set()
            for line in (proc / 'maps').read_text().splitlines():
                fields = line.split()
                if len(fields) >= 6 and fields[-1].endswith('libc.so.6'):
                    mapped.add(fields[-1])
            overrides = any(item.startswith((b'LD_PRELOAD=', b'LD_LIBRARY_PATH=', b'LD_AUDIT='))
                            for item in (proc / 'environ').read_bytes().split(b'\0'))
            live.append({'pid': int(proc.name), 'libc_files': [
                {'path': str(file), 'sha256': sha(Path(file).read_bytes())} for file in sorted(mapped)],
                'loader_override_environment_present': overrides})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue

    for key in EXPECTED:
        if sha(getattr(args, key).read_bytes()) != before[key]['sha256']:
            raise ValueError('Installed input changed during capture: ' + key)
    capture = {
        'schema': 'rattle-libc-installed-input-capture-v1',
        'status': 'passed', 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Pinned files and observed loader resolution; no loader or libc proof is claimed by this capture.',
        'inputs': before, 'libc_build_id': build_ids[0],
        'libc_version': subprocess.check_output(['getconf', 'GNU_LIBC_VERSION'], text=True).strip(),
        'libc_package': subprocess.check_output(['dpkg-query', '-W', '-f=${Package} ${Version}', 'libc6:amd64'], text=True),
        'monitor_needed': needed, 'loader_command': command,
        'loader_environment': environment, 'loader_resolved_files': resolved,
        'virtual_objects': virtual, 'system_preload_absent_or_empty': True,
        'live_matching_monitors': live,
        'live_monitor_binding_observed': bool(live),
        'relocated_addresses_recorded': False,
        'input_bytes_unchanged_before_after': True,
        'target_outputs_assumed_or_tested': False,
        'whole_native_verdict': False,
    }
    (args.out / 'capture.json').write_text(json.dumps(capture, indent=2) + '\n')
    manifest = {file.name: {'sha256': sha(file.read_bytes()), 'size_bytes': file.stat().st_size}
                for file in sorted(args.out.iterdir()) if file.is_file()}
    (args.out / 'input-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = args.out.with_suffix('.tar.gz')
    with tarfile.open(archive, 'x:gz', compresslevel=1) as tar:
        for file in sorted(args.out.iterdir()):
            tar.add(file, arcname=file.name, recursive=False)
    print(json.dumps({'status': 'captured', 'capture_dir': str(args.out),
                      'archive_path': str(archive), 'archive_sha256': sha(archive.read_bytes()),
                      'archive_size_bytes': archive.stat().st_size,
                      'input_manifest_sha256': sha((args.out / 'input-manifest.json').read_bytes()),
                      'live_monitor_binding_observed': bool(live),
                      'relocated_addresses_recorded': False}, indent=2))


if __name__ == '__main__':
    main()
