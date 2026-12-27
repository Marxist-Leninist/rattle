#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish a verified bounded native GEMM optimization experiment through an already authenticated gh.

Run on GETH only when publication is authorized. Both refs move atomically with
explicit old OIDs and force=False. No credentials are read or printed here.
Existing experiment contents require --update-existing before replacement.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time

REPOSITORIES = ('Marxist-Leninist/rattle', 'Marxist-Leninist/rattle-private')
PREFIX = 'experiments/rattle-optimization-20261227'
BRANCH = 'experiment/rattle-optimization-20261227'
LABEL = 'Rattle bounded native GEMM optimization'
ZERO_OID = '0' * 40
EXPECTED = {'scope': 'Fixed two-candidate native GEMM loop; strict guard/index/emission gates and finite GPU qualification; one six-cell index plus separately labeled original-family comparison; no active trainer or production selector changes'}
UPDATE_REFS = '''mutation($input: UpdateRefsInput!) {
  updateRefs(input: $input) { clientMutationId }
}'''
# API contract: https://docs.github.com/en/graphql/reference/git#updaterefs


class APIError(RuntimeError):
    def __init__(self, message, status=None, rejected=False):
        super().__init__(message)
        self.status, self.rejected = status, rejected


def api(endpoint, method='GET', payload=None):
    command = ['gh', 'api', endpoint, '--method', method]
    if payload is not None:
        command += ['--input', '-']
    try:
        p = subprocess.run(command, input=json.dumps(payload) if payload is not None else None,
                           text=True, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired as exc:
        raise APIError(f'GitHub request timed out; outcome may be unknown: {method} {endpoint}') from exc
    try:
        doc = json.loads(p.stdout) if p.stdout.strip() else {}
    except json.JSONDecodeError as exc:
        raise APIError(f'Invalid GitHub JSON: {method} {endpoint}') from exc
    if isinstance(doc, dict) and doc.get('errors'):
        raise APIError('GraphQL rejected request: ' + json.dumps(doc['errors'])[:1500],
                       rejected=True)
    if p.returncode:
        match = re.search(r'HTTP (\d{3})', p.stderr)
        status = int(match.group(1)) if match else None
        raise APIError(f'GitHub API failed: {method} {endpoint}: {p.stderr[:1000]}', status)
    return doc


def save_receipt(path, result):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def safe_relative(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or str(p) != name or '\\' in name:
        raise ValueError('Unsafe relative path: ' + repr(name))
    return p


def stage_snapshot(stage):
    files = {}
    for path in sorted(stage.rglob('*')):
        if path.is_symlink():
            raise ValueError('Stage must not contain symlinks: ' + str(path))
        if path.is_file():
            name = path.relative_to(stage).as_posix()
            safe_relative(name)
            files[name] = path.read_bytes()
    return files


def load_stage(stage, result):
    files = stage_snapshot(stage)
    for name in ('verify_release.py', 'RELEASE.json'):
        if name not in files:
            raise ValueError('Missing staged input: ' + name)
    manifest = json.loads(files['RELEASE.json'])
    declared = manifest.get('files')
    if not isinstance(declared, dict) or 'verify_release.py' not in declared:
        raise ValueError('RELEASE.json must map files to bytes/sha256, including verify_release.py')
    allowed = set(declared) | {'RELEASE.json', 'SHA256SUMS.txt'}
    if set(files) - allowed:
        raise ValueError('Unmanifested staged files: ' + ', '.join(sorted(set(files) - allowed)))
    for name, expected in declared.items():
        safe_relative(name)
        raw = files[name]
        if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise ValueError('Manifest mismatch: ' + name)
    result['stage_manifest_sha256'] = hashlib.sha256(files['RELEASE.json']).hexdigest()
    result['files'] = {name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                       for name, raw in files.items()}
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    checked = subprocess.run([sys.executable, '-B', str(stage / 'verify_release.py')],
                             cwd=stage, env=env, text=True, capture_output=True, timeout=120)
    result['release_verifier'] = {'returncode': checked.returncode,
                                  'stdout': checked.stdout[-12000:], 'stderr': checked.stderr[-12000:]}
    if checked.returncode:
        raise ValueError('Staged release verification failed')
    if stage_snapshot(stage) != files:
        raise ValueError('Staged files changed during verification')
    return files


def readme_bullet(prefix):
    return (f'- [{LABEL}]({prefix}/): two fixed native FP32 GEMM proposals with strict proof/emission admission, '
            'complete numerical and replay checks, and a matched six-cell combined index. '
            'Historical 2.55 and the original three-shape family retained separately; experimental operator results, not complete training or Dory Q4 speed.\n')


def owned_line(text):
    matches = [line for line in text.splitlines(keepends=True)
               if line.startswith(f'- [{LABEL}](')]
    if len(matches) > 1:
        raise ValueError('Multiple owned README entries; refusing an ambiguous edit')
    return matches[0] if matches else None


def updated_readme(original, prefix, update_existing):
    bullet = readme_bullet(prefix)
    old = owned_line(original)
    if old:
        if old != bullet and not update_existing:
            raise ValueError('Different existing README entry requires --update-existing')
        return original.replace(old, bullet, 1)
    marker = '## Latest experiment updates (27 December 2026)\n\n'
    if marker in original:
        return original.replace(marker, marker + bullet, 1)
    first, separator, rest = original.partition('\n')
    return first + '\n\n' + marker + bullet + ('\n' + rest if separator else '')


def ref_oid(repo, branch, missing=False):
    try:
        return api(f'repos/{repo}/git/ref/heads/{quote(branch, safe="/")}')['object']['sha']
    except APIError as exc:
        if missing and exc.status == 404:
            return ZERO_OID
        raise


def read_bytes(repo, path, commit):
    doc = api(f'repos/{repo}/contents/{quote(path, safe="/")}?ref={quote(commit, safe="")}')
    if not isinstance(doc, dict) or doc.get('type') != 'file':
        raise ValueError('Expected a committed regular file: ' + path)
    # Contents omits inline content for larger files; immutable Git blobs remain
    # readable. Compare bytes, not just reported digest or upload acknowledgement.
    if doc.get('encoding') != 'base64':
        doc = api(f'repos/{repo}/git/blobs/{doc["sha"]}')
    if doc.get('encoding') != 'base64':
        raise ValueError('No base64 content returned for ' + path)
    raw = base64.b64decode(''.join(doc['content'].split()), validate=True)
    if doc.get('size', len(raw)) != len(raw):
        raise ValueError('Truncated content returned for ' + path)
    return raw


def subtree_oid(repo, root_tree, path):
    tree = root_tree
    for component in PurePosixPath(path).parts:
        doc = api(f'repos/{repo}/git/trees/{tree}')
        if doc.get('truncated'):
            raise ValueError('Truncated tree response')
        found = [entry for entry in doc['tree'] if entry['path'] == component]
        if not found:
            return None
        if len(found) != 1 or found[0]['type'] != 'tree':
            raise ValueError('Experiment path conflicts with an existing non-directory')
        tree = found[0]['sha']
    return tree


def publish_repository(repo, files, args, result):
    record = {'repository': repo, 'status': 'uploading', 'attempts': []}
    result['repositories'].append(record)
    save_receipt(args.receipt, result)
    repository_id = api(f'repos/{repo}')['node_id']

    def upload(item):
        name, raw = item
        blob = api(f'repos/{repo}/git/blobs', 'POST',
                   {'encoding': 'base64', 'content': base64.b64encode(raw).decode('ascii')})
        return {'path': name, 'mode': '100644', 'type': 'blob', 'sha': blob['sha']}

    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(upload, sorted(files.items())))
    package_tree = api(f'repos/{repo}/git/trees', 'POST', {'tree': entries})['sha']
    baseline = None
    for attempt in range(5):
        head = ref_oid(repo, 'main')
        branch_head = ref_oid(repo, args.branch, missing=True)
        commit = api(f'repos/{repo}/git/commits/{head}')
        prior_tree = subtree_oid(repo, commit['tree']['sha'], args.prefix)
        original = read_bytes(repo, 'README.md', head).decode('utf-8')
        state = (prior_tree, owned_line(original), branch_head)
        if baseline is None:
            baseline = state
        elif state != baseline:
            raise RuntimeError('Experiment subtree, owned README line or branch changed concurrently; preserved')
        if prior_tree not in (None, package_tree) and not args.update_existing:
            raise RuntimeError('Existing experiment content differs; inspect before --update-existing')
        updated = updated_readme(original, args.prefix, args.update_existing)
        rb = api(f'repos/{repo}/git/blobs', 'POST', {'encoding': 'utf-8', 'content': updated})
        tree = api(f'repos/{repo}/git/trees', 'POST', {
            'base_tree': commit['tree']['sha'], 'tree': [
                {'path': args.prefix, 'mode': '040000', 'type': 'tree', 'sha': package_tree},
                {'path': 'README.md', 'mode': '100644', 'type': 'blob', 'sha': rb['sha']},
            ]})
        new = api(f'repos/{repo}/git/commits', 'POST', {
            'message': 'Qualify bounded native GEMM proposals with strict admission and matched paired benchmark',
            'tree': tree['sha'], 'parents': [head]})
        attempt_record = {'parent': head, 'branch_before': branch_head,
                          'commit': new['sha'], 'tree': tree['sha'], 'ref_status': 'pending'}
        record['attempts'].append(attempt_record)
        save_receipt(args.receipt, result)
        updates = [
            {'name': 'refs/heads/main', 'beforeOid': head, 'afterOid': new['sha'], 'force': False},
            {'name': 'refs/heads/' + args.branch, 'beforeOid': branch_head,
             'afterOid': new['sha'], 'force': False},
        ]
        try:
            api('graphql', 'POST', {'query': UPDATE_REFS, 'variables': {'input': {
                'repositoryId': repository_id, 'refUpdates': updates}}})
            attempt_record['ref_status'] = 'atomic_cas_succeeded'
        except APIError as exc:
            attempt_record.update(error=str(exc), ref_status='outcome_uncertain')
            save_receipt(args.receipt, result)
            current = (ref_oid(repo, 'main'), ref_oid(repo, args.branch, missing=True))
            attempt_record.update(error=str(exc), observed_main=current[0], observed_branch=current[1])
            if current == (new['sha'], new['sha']):
                attempt_record['ref_status'] = 'succeeded_confirmed_by_readback'
            elif exc.rejected and current[0] != head and current[1] == branch_head:
                attempt_record['ref_status'] = 'rejected_concurrent_main_retry'
                save_receipt(args.receipt, result)
                continue
            else:
                attempt_record['ref_status'] = 'rejected' if exc.rejected else 'outcome_uncertain'
                raise
        record.update(commit=new['sha'], tree=tree['sha'], status='verifying',
                      branch=args.branch, readme_sha256=hashlib.sha256(updated.encode()).hexdigest())
        save_receipt(args.receipt, result)
        break
    else:
        raise RuntimeError('Main changed during five attempts; no forced updates attempted')

    def verify(item):
        name, raw = item
        if read_bytes(repo, args.prefix + '/' + name, record['commit']) != raw:
            raise RuntimeError('Published bytes differ: ' + repo + '/' + name)
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify, sorted(files.items())))
    if read_bytes(repo, 'README.md', record['commit']) != updated.encode():
        raise RuntimeError('Published README bytes differ')
    record.update(status='verified', files_verified=len(verified),
                  readback_at_commit=record['commit'],
                  observed_main_after_readback=ref_oid(repo, 'main'),
                  observed_branch_after_readback=ref_oid(repo, args.branch),
                  url=f'https://github.com/{repo}/tree/{record["commit"]}/{args.prefix}')
    save_receipt(args.receipt, result)
    print(json.dumps({key: record[key] for key in ('repository', 'commit', 'status', 'files_verified', 'url')}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--receipt', type=Path, required=True)
    ap.add_argument('--prefix', default=PREFIX)
    ap.add_argument('--branch', default=BRANCH)
    ap.add_argument('--update-existing', action='store_true',
                    help='Replace only this owned experiment subtree and README entry')
    args = ap.parse_args()
    args.receipt = args.receipt.resolve()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.receipt.open('x', encoding='utf-8') as handle:
            handle.write('{}\n')
    except FileExistsError:
        ap.error('Receipt path must be fresh; inspect the previous outcome before retrying')
    result = {'schema': 'rattle.gemm.optimization.publication.v1',
              'started_at_unix': time.time(), 'status': 'running',
              'prefix': args.prefix, 'branch': args.branch, 'expected_review': EXPECTED,
              'repositories': [], 'atomic_ref_cas': True, 'force_updates': False}
    try:
        safe_relative(args.prefix)
        safe_relative(args.branch)
        if not args.prefix.startswith('experiments/') or args.branch in ('main', 'master'):
            raise ValueError('Expected an experiment prefix and separate branch')
        stage = args.stage.resolve()
        if args.receipt.is_relative_to(stage):
            raise ValueError('Receipt must be outside the staged release')
        save_receipt(args.receipt, result)
        files = load_stage(stage, result)
        save_receipt(args.receipt, result)
        for repo in REPOSITORIES:
            publish_repository(repo, files, args, result)
        result['status'] = 'passed'
        return 0
    except BaseException as exc:
        committed = any(any(a.get('ref_status', '').startswith(('atomic_cas_succeeded', 'succeeded_'))
                            for a in repo['attempts']) for repo in result['repositories'])
        uncertain = any(any(a.get('ref_status') in ('pending', 'outcome_uncertain')
                            for a in repo['attempts']) for repo in result['repositories'])
        status = 'outcome_uncertain' if uncertain else ('partial_or_unverified' if committed else 'failed')
        result.update(status=status,
                      error_type=type(exc).__name__, error=str(exc),
                      retry_requires_receipt_review=True)
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 1
    finally:
        result['finished_at_unix'] = time.time()
        save_receipt(args.receipt, result)


if __name__ == '__main__':
    raise SystemExit(main())
