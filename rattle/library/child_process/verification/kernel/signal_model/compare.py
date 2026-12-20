#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-check the Rattle test vectors against the compiled Linux decision."""
from pathlib import Path
import itertools
import json
import re
import sys
from crosscheck import main as run_c, require, sha


def audit(c,program):
    truth={tuple(r['bits']):r['signal_pending_state'] for r in c['cases']}
    tests=re.findall(r'if (!?)signal_pending_state\(([a-z ,]+)\) \{ return (\d+); \}',program)
    require(len(truth)==len(tests)==32,'missing test case')
    seen=set()
    for negated,params,number in tests:
        args=tuple({'false':False,'true':True}[x] for x in params.split(', '))
        require(args not in seen and 0<int(number)<256 and truth[args]==bool(negated),'wrong expected result')
        seen.add(args)
    require(seen==set(truth),'duplicate or missing signal cases')
    tests=re.findall(r'if observed\(([0-9 ,]+)\) != ([12]) \{ return (\d+); \}',program)
    order={r:1 if r[1]<r[3] else 2 for r in itertools.permutations(range(4))
           if r[0]<r[3] and r[1]<r[2]}
    require(len(tests)==len(order)==6,'event case count')
    for args,expect,number in tests:
        item=tuple(int(x) for x in args.split(', '))
        require(item in order and order.pop(item)==int(expect) and 0<int(number)<256,'rank case')
    require(not order,'missed event orders')


if __name__=='__main__':
    c=run_c(sys.argv[1])
    program=Path(sys.argv[2]).read_bytes()
    audit(c,program.decode())
    c['cases'][6]['signal_pending_state']=not c['cases'][6]['signal_pending_state']
    try:
        audit(c,program.decode())
    except ValueError as e:
        require(str(e)=='wrong expected result','unexpected error mode')
    else:
        raise ValueError('incorrect result accepted')
    print(json.dumps(dict(matched_signal_cases=32,matched_event_orders=6,mutant_rejected=True,
        c_source_sha256=c['compiled_source_sha256'],rattle_main_sha256=sha(program),
        comparator_sha256=sha(Path(__file__).read_bytes())),indent=2))
