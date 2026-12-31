# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-budget, pass-rate-based prompt routing for a six-exit experiment."""
from pathlib import Path
from collections import Counter
import hashlib,json,random
SIZE=50
SLOTS=(6,)*5+(5,)*5+(4,)*5+(3,)*5+(2,)*5+(1,)*25
def eligible(wins):
    if type(wins)is not int or not 0<=wins<=8:raise ValueError('expected a count out of eight')
    return 0<wins<8
def route(wins,draws,tie,*,guided):
    if type(guided)is not bool:raise ValueError('guided must be boolean')
    if not len(wins)==len(draws)==len(tie)==SIZE:raise ValueError('expected 50 prompts')
    if not all(eligible(w)for w in wins):raise ValueError('use only mixed groups')
    if not all(type(u)is int and 0<=u<100000 for u in draws):raise ValueError('invalid random rank')
    if not all(type(i)is int for i in tie)or sorted(tie)!=list(range(SIZE)):raise ValueError('invalid tie order')
    hist=Counter(wins)
    ranks={k:2*sum(n for j,n in hist.items()if j<k)+hist[k]for k in hist}
    priority=[(3000*ranks[w]+7*u)if guided else 10*u for w,u in zip(wins,draws)]
    order=sorted(range(SIZE),key=lambda i:(priority[i],tie[i]))
    result=[0]*SIZE
    for i,k in zip(order,SLOTS):result[i]=k
    if sorted(result)!=sorted(SLOTS)or sum(result)!=125:raise RuntimeError('fixed loop budget changed')
    return result
def audit():
    rng=random.Random(1973);total=0
    for n in range(1000):
        wins=[rng.randint(1,7)for _ in range(SIZE)];draws=[rng.randrange(100000)for _ in wins]
        tie=rng.sample(range(50),50)
        for alpha in (False,True):
            a=route(wins,draws,tie,guided=alpha)
            # Independent ranks using counts on the entire ordered list.
            midpoint=[sum(int(v<x)+int(v<=x)for v in wins)for x in wins]
            reference=sorted((3000*midpoint[j]+7*draws[j]if alpha else 10*draws[j],tie[j],j)for j in range(50))
            assert [a[j]for _,_,j in reference]==list(SLOTS)
            assert Counter(a)=={1:25,2:5,3:5,4:5,5:5,6:5}
            total+=sum(a)
    for invalid in [-1,0,8,9,1.,False,'5']:
        try:route([invalid]*50,[0]*50,list(range(50)),guided=True)
        except ValueError:pass
        else:raise AssertionError('invalid group')
    for w in range(1,8):
        assert route([w]*50,[50]*50,list(range(50)),guided=True)==list(SLOTS)
    assert total==250000
    print('2,000 assignments, 100,000 prompts and 250,000 selected visits checked.')
if __name__=='__main__':audit()
