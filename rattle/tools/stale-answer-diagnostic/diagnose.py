#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two explicitly supplied proof files for a standalone Rattle crate.

This is a diagnostic replay, not a compiler patch or proof replacement.
Both attempts use immutable copies of the same source in a new output tree.
A successful alternate attempt never changes a failed primary exit status.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess

P = pathlib.Path
LIBS = ('core', 'os', 'access', 'heap', 'global', 'alloc', 'std')
COMPILER_SHA = '49a6dd26898f02f8bb9246bb3ecb547da404076d3b396b8555c92532fe9a9c2f'
KIT_SHA = '90ee3b04ff4e632c81a15c1fe3c36537e562878bd1b66599a6dc03125b15a773'
MAX_SOURCE = 1 << 20

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_input(p, extension):
    p = p.resolve(strict=True)
    if not p.is_file() or p.suffix != extension or p.stat().st_size > MAX_SOURCE:
        raise ValueError(f'expected a <=1 MiB local {extension} source file: {p}')
    data = p.read_bytes()
    data.decode('utf-8', errors='strict')
    if len(data) > MAX_SOURCE:
        raise ValueError('input grew past limit')
    return data

class Kit:
    def __init__(self, release):
        self.release = release.resolve()
        self.compiler = self.release / 'rattle'
        self.pre = self.release / 'prove/prebuilt'
        self.source = self.release / 'prove/source'
        if sha(self.compiler) != COMPILER_SHA or sha(self.release / 'prove/KIT.json') != KIT_SHA:
            raise ValueError('pinned compiler/kit mismatch')
        recipe = json.loads((self.release / 'prove/recipe.json').read_text())
        original = next(x['args'] for x in recipe
                        if x['label'] == '//bazel:checked_logic' and x['mnemonic'] == 'RattleLogic')
        logic = []
        for i, v in enumerate(original):
            if v == '--logic':
                name, rel = original[i+1].split('=', 1)
                loc = (self.source / rel).resolve()
                if not loc.is_relative_to(self.source.resolve()):
                    raise ValueError('logic path outside kit')
                logic += ['--logic', name + '=' + str(loc)]
        self.common = ['--threads', '2', '--logic-hashes', self.release/'prove/logic.hashes',
                       *logic, '--checked-logic', self.pre/'checked_logic']
        self.iface = [w for c in ('core','std') for w in ('--interface', self.lib(c,'rti'))]
        self.deps = [w for c in LIBS for w in ('--contracts', self.lib(c,'contracts'))]

    def lib(self, crate, ext):
        return self.pre/'library'/crate/(crate+'.'+ext)

    def run(self, args, log, home, timeout):
        try:
            with log.open('xb') as f:
                result = subprocess.run([str(x) for x in args], cwd=self.source,
                    env={'PATH':'/usr/bin:/bin', 'HOME':str(home)}, stdout=f,
                    stderr=subprocess.STDOUT, timeout=timeout)
            rc = result.returncode
        except subprocess.TimeoutExpired:
            rc = None
        return {'rc':rc, 'sha256':sha(log), 'file':log.name}

    def attempt(self, path, crate, source_bytes, proof_bytes, timeout):
        path.mkdir()
        src=path/'input.rt'; proof=path/'Lib.antt'; theorem=path/'out.theorem'; typing=path/'out.typing'
        src.write_bytes(source_bytes); proof.write_bytes(proof_bytes)
        row={'source_sha256':sha(src), 'proof_sha256':sha(proof)}
        row['theorem']=self.run([self.compiler,'theorem','--crate-name',crate,
            '--output',theorem,*self.common,*self.iface,*self.deps,
            '--antt','Lib.antt='+str(proof),'--untracked',src],
            path/'theorem.log',path,timeout)
        if row['theorem']['rc']==0 and theorem.is_file():
            row['theorem_sha256']=sha(theorem)
            row['typing']=self.run([self.compiler,'typing','--crate-name',crate,
                '--output',typing,*self.common,*self.deps,theorem],path/'typing.log',path,timeout)
            if row['typing']['rc']==0 and typing.is_file():
                row['typing_sha256']=sha(typing)
        row['passed']='typing_sha256' in row
        if sha(src)!=row['source_sha256'] or sha(proof)!=row['proof_sha256']:
            raise RuntimeError('input copy changed during run')
        return row

def answer_location(report, proof_path, answer):
    # Require the named declaration in the actual AnTT source excerpt of
    # an error location, not an arbitrary occurrence in a hint or prose.
    anchor = re.compile(r'^\s*--> '+re.escape(str(proof_path))+r':(\d+):\d+\s*$')
    lines=report.splitlines()
    for i,line in enumerate(lines):
        match=anchor.match(line)
        if match:
            definition=re.compile(r'^\s*'+re.escape(match[1])+r'\s*\|\s*(?:pub\s+)?'+re.escape(answer)+r'(?=\s|:|=|$)')
            if any(definition.match(x) for x in lines[i+1:i+7]):
                return True
    return False

def goal_visible(report, goal, function):
    # Goal names need not be unique across functions. Check the selected
    # function's diagnostic block, not arbitrary text from another failure.
    header=re.compile(r'^error: `'+re.escape(function)+r'` has goals that ')
    error=re.compile(r'^error(?:\[[^\]]+\])?:')
    target=re.compile(r'^\s*goal '+re.escape(goal)+r', line \d+\s*:')
    active=False
    for line in report.splitlines():
        if error.match(line):
            active=bool(header.match(line))
        elif active and target.match(line):
            return True
    return False

def classify(primary, alternate, primary_text, alternate_text, proof_path, answer, goal, function):
    if primary['passed']:
        return 'primary_passed'
    if primary['theorem']['rc'] != 1 or not answer_location(primary_text,proof_path,answer):
        return 'primary_failed_elsewhere_or_infrastructure'
    if alternate is None:
        return 'primary_named_answer_error_only'
    if alternate['passed']:
        return 'alternate_proved_primary_still_failed'
    if alternate['theorem']['rc']==1 and goal_visible(alternate_text,goal,function):
        return 'alternate_reports_selected_open_goal_primary_still_failed'
    return 'alternate_inconclusive_primary_still_failed'

def diagnose(release, work, crate, source, primary, alternate, answer, goal, function, timeout=90):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',crate):
        raise ValueError('invalid crate name')
    for name in (answer,goal,function):
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',name):
            raise ValueError('invalid ASCII answer or goal name')
    if not answer.startswith(function+'-'):
        raise ValueError('answer must name the selected function')
    if not 1<=timeout<=180:
        raise ValueError('timeout must be 1..180 seconds per command')
    src,hand,alt=(read_input(source,'.rt'),read_input(primary,'.antt'),read_input(alternate,'.antt'))
    if hand==alt:
        raise ValueError('alternate proof must be explicitly different')
    work=work.resolve()
    kit=Kit(release)
    work.mkdir(parents=True,exist_ok=False)
    a=kit.attempt(work/'primary',crate,src,hand,timeout)
    at=(work/'primary/theorem.log').read_text(errors='replace')
    b=None;bt=''
    if not a['passed'] and a['theorem']['rc']==1 and answer_location(at,work/'primary/Lib.antt',answer):
        b=kit.attempt(work/'alternate',crate,src,alt,timeout)
        bt=(work/'alternate/theorem.log').read_text(errors='replace')
    outcome=classify(a,b,at,bt,work/'primary/Lib.antt',answer,goal,function)
    receipt={'classification':outcome,'crate':crate,'answer':answer,'goal':goal,'function':function,
             'compiler_sha256':COMPILER_SHA,'kit_metadata_sha256':KIT_SHA,
             'primary':a,'alternate':b,'primary_passed':a['passed']}
    (work/'diagnosis.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=P);parser.add_argument('work',type=P)
    parser.add_argument('source',type=P);parser.add_argument('primary',type=P)
    parser.add_argument('alternate',type=P)
    parser.add_argument('--crate',required=True);parser.add_argument('--answer',required=True)
    parser.add_argument('--goal',required=True);parser.add_argument('--function',required=True);parser.add_argument('--timeout',type=int,default=90)
    a=parser.parse_args()
    r=diagnose(a.release,a.work,a.crate,a.source,a.primary,a.alternate,a.answer,a.goal,a.function,a.timeout)
    print(json.dumps(r,indent=2))
    return 0 if r['primary_passed'] else 1

if __name__=='__main__':
    raise SystemExit(main())
