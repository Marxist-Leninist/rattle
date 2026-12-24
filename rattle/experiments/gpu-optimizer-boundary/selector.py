#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measured-only dispatch evidence; not a runtime scheduler or formal proof."""
import hashlib,json,pathlib,statistics
P=pathlib.Path
PIN='860ff4f9f9fb64569a001b957caf90719da0b6840d4a8a720594718c6ab03f1e'
def load():
    b=(P(__file__).parent/'boundary-result.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==PIN
    return json.loads(b)
def robust(row,transfer):
    cpu=row['cpu_numpy_ns']
    gpu=row['gpu_transfer_ns' if transfer else 'gpu_resident_ns']
    if max(cpu)<min(gpu):return 'cpu_numpy'
    if max(gpu)<min(cpu):return 'gpu'
    return 'abstain'
def select(n,transfer,matching_profile=True):
    if not matching_profile or n<=0:return {'decision':'abstain','basis':'unmatched hardware/workload'}
    observations={int(k):v for k,v in load()['measurements'].items()}
    if n in observations:
        return {'decision':robust(observations[n],transfer),'basis':'all five sample intervals separated at measured size'}
    p=sorted(observations)
    for lo,hi in zip(p,p[1:]):
        if lo<n<hi:
            left=robust(observations[lo],transfer);right=robust(observations[hi],transfer)
            return {'decision':'abstain','candidate':left if left==right else 'unresolved','basis':'not measured; adjacent endpoint recommendation only','bracket':[lo,hi]}
    return {'decision':'abstain','basis':'outside measured sizes; no extrapolation'}
def main():
    for n in (4096,16384,65536,131072,262144):
        print(n,select(n,False),select(n,True))
    assert [select(n,False)['decision'] for n in (4096,16384,65536,131072,262144)]==['cpu_numpy','cpu_numpy','gpu','gpu','gpu']
    assert all(select(n,True)['decision']=='cpu_numpy' for n in (4096,16384,65536,131072,262144))
    assert select(32768,False)['candidate']=='unresolved'
    assert select(100000,False)['candidate']=='gpu' and select(100000,False)['decision']=='abstain'
    assert select(1048576,True)['decision']=='abstain'
    assert select(65536,False,False)['decision']=='abstain'
if __name__=='__main__':main()
