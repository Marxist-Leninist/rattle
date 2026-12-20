#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the pinned Linux pending-signal decision on all five relevant input bits."""
import hashlib

import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

def require(ok,what):
    if not ok:
        raise ValueError(what)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def fetch(tar,path,reviewed):
    raw=tar.extractfile('ubuntu-headers/'+path).read()
    require(sha(raw)==reviewed,'different Linux input '+path)
    return raw.decode()

def define(s,n):
    rows=re.findall(r'^#define\s+'+n+r'\s+(\w+)',s,re.M)
    require(len(rows)==1,'bad Linux definition '+n)
    return '#define '+n+' '+rows[0]+'\n'

def main(archive):
    with tarfile.open(archive,'r:gz') as tar:
        text=fetch(tar,'include/linux/sched/signal.h','a75bbac9ed66dba7336af437d3ed5ca8c8257e49aa439fdc571b7ff54820ccbf')
        flags=fetch(tar,'arch/x86/include/asm/thread_info.h','e308116ed6da6429fb181368d6afef996b124431cc87a3898a6c3850a867b988')
        masks=fetch(tar,'include/linux/sched.h','b6f48ef169fd0ca1c1d20da47836f18bec4120e5def4147dd8043b60963ae494')
    macro=''.join(define(flags,x) for x in ['TIF_NOTIFY_SIGNAL','TIF_SIGPENDING'])
    macro+=''.join(define(masks,x) for x in ['TASK_INTERRUPTIBLE','TASK_WAKEKILL'])
    start=text.index('static inline int task_sigpending(')
    end=text.index('\n}',text.index('static inline int signal_pending_state('))+2
    bodies=text[start:end]
    source=macro+"""
#include <stdio.h>
struct pending { unsigned long signal; };
struct task_struct { unsigned int thread_flags; struct pending pending; };
#define unlikely(b) (b)
#define test_tsk_thread_flag(p,n) (((p)->thread_flags >> (n)) & 1U)
#define SIGKILL 9
static inline int sigismember(unsigned long *p,int n) { return (*p >> (n-1)) & 1UL; }
"""+bodies+"""
int main(void) {
    for (unsigned i=0; i<32; i++) {
        unsigned state=(i&1?TASK_INTERRUPTIBLE:0)|(i&2?TASK_WAKEKILL:0);
        struct task_struct t = { (i&4?1U<<TIF_SIGPENDING:0)|(i&8?1U<<TIF_NOTIFY_SIGNAL:0),
                                { i&16?1UL<<(SIGKILL-1):0 } };
        printf("%u %d %d\\n",i,!!signal_pending_state(state,&t),!!fatal_signal_pending(&t));
    }
}
"""
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/'cross.c'
        exe=Path(d)/'predicate'
        src.write_text(source)
        subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2',src,'-o',exe],check=True)
        rows=subprocess.check_output([exe],text=True).splitlines()
    require(len(rows)==32,'incomplete enumeration')
    values=[]
    for idx,row in enumerate(rows):
        i,wake,fatal=map(int,row.split())
        args=[bool(i & (1<<k)) for k in range(5)]
        interruptible,wakekill,pending,notify,kill=args
        require(i==idx and wake==((pending or notify) and (interruptible or (wakekill and kill)))
                and fatal==(pending and kill),'mismatch for input '+row)
        values.append(dict(bits=args,signal_pending_state=bool(wake),fatal_signal_pending=bool(fatal)))
    return dict(input_order=['interruptible','wakekill','pending','notify','kill'],cases=values,
                compiled_source_sha256=sha(source.encode()),body_sha256=sha(bodies.encode()),
                cc=subprocess.check_output(['cc','--version'],text=True).splitlines()[0])

if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
