import subprocess, json, hashlib
from pathlib import Path
W = Path('<work>/moments'); src = (W / 'c_d6bf657f/oracle.py').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == '0d3f9b9e78a269751d4b9fa9c1f3743464ea10b3e200eba7cebf8b46028a6f46'
M = [
 ('om1_pooled_drops_cross_term', 'n*(nb*da+na*db)+(nb*sa-na*sb)**2', 'n*(nb*da+na*db)'),
 ('om2_cross_wrong_sign', 'c=x[0]*p-x[1]*y[1]', 'c=x[0]*p+x[1]*y[1]'),
 ('om3_scatter_off_by_one', '    return n*q-s*s', '    return n*q-s*s+1'),
 ('om4_gate_strict', 'return c*c<=dx*dy', 'return c*c<dx*dy'),
 ('om5_sample_uses_n_squared', 'F(dx,n*(n-1))==variance(a,True)', 'F(dx,n*n)==variance(a,True)'),
 ('om6_gate_always_true', 'return c*c<=dx*dy', 'return True'),
 ('om7_gate_off_by_one_lenient', 'return c*c<=dx*dy', 'return c*c<=dx*dy+1'),
 ('om8_gate_lenient_factor2', 'return c*c<=dx*dy', 'return c*c<=2*dx*dy+2'),
 ('om9_moments_square_sum_wrong', 'return len(v),sum(v),sum(x*x for x in v)', 'return len(v),sum(v),sum(x*x for x in v)+len(v)'),
 ('om10_population_cov_wrong_den', 'F(c,n*n)==covariance(a,b)', 'F(c,n*(n-1) or 1)==covariance(a,b)'),
]
rows = []
for name, old, new in M:
    assert src.count(old) == 1, (name, src.count(old))
    p = W / 'oracle_mut' / (name + '.py')
    if not p.exists(): p.write_text(src.replace(old, new))
    r = subprocess.run(['nice', '-n', '19', 'timeout', '60', 'python3', '-I', str(p)], capture_output=True, text=True)
    last = (r.stderr.strip().splitlines() or [''])[-1]
    rows.append({'mutant': name, 'rc': r.returncode, 'detected': r.returncode != 0, 'last_stderr': last[:80], 'stdout_bytes': len(r.stdout)})
    print(rows[-1], flush=True)
(W / 'out' / 'authors_oracle_mutation.json').write_text(json.dumps(rows, indent=1) + '\n')
