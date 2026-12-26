import json,hashlib,math,re
src=open('pub/gpu/rattle_gpu_swiglu.rt',encoding='utf-8').read()
pm=json.load(open('pub/gpu/out/proof_mutants.json'))
mut={'ex2_to_log2':('imm_word(0x7308, 0, 0, 0),       top_word(0x03fe24, 0x0000000800)','imm_word(0x7308, 0, 0, 0),       top_word(0x03fe24, 0x0000000c00)'),
 'reciprocal_to_rsqrt':('imm_word(0x7308, 9, 0, 0),       top_word(0x03fe22, 0x0000001000)','imm_word(0x7308, 9, 0, 0),       top_word(0x03fe22, 0x0000001400)'),
 'gate_operand_to_x':('imm_word(0x7220, 8, 2, 4),       top_word(0x008fc8, 0x0000400000)','imm_word(0x7220, 8, 2, 2),       top_word(0x008fc8, 0x0000400000)')}
for m in pm['mutants']:
    old,new=mut[m['name']]; assert src.count(old)==1
    h=hashlib.sha256(src.replace(old,new).encode()).hexdigest()
    print('mutant',m['name'],'rc',m['returncode'],'emitted',m['theorem_emitted'],'source sha reproduced:',h==m['source_sha256'],'elapsed %.1fs'%m['elapsed_s'])
g=json.load(open('pub/gpu/out/gpu_results.json')); p=g['performance']
names=['rattle_fused_swiglu','rattle_three_kernel','pytorch_eager_swiglu']
med={n:[s['times'][n]['device_us_median'] for s in p['sizes']] for n in names}
import statistics
for s in p['sizes']:
    for n in names:
        t=s['times'][n]; assert abs(statistics.median(t['device_us_trials'])-t['device_us_median'])<1e-12 and len(t['device_us_trials'])==7
gm={n:math.exp(sum(math.log(v) for v in med[n])/4) for n in names}
print('medians',med)
print('geomeans',gm)
print('speedup vs three-kernel %.4f (README 3.315) ; vs eager %.4f (README 1.853)'%(gm['rattle_three_kernel']/gm['rattle_fused_swiglu'],gm['pytorch_eager_swiglu']/gm['rattle_fused_swiglu']))
print('index three-kernel %.4f (README 30.1667) eager %.4f (README 53.9687)'%(100*gm['rattle_fused_swiglu']/gm['rattle_three_kernel'],100*gm['rattle_fused_swiglu']/gm['pytorch_eager_swiglu']))
readme=open('pub/gpu/README.md',encoding='utf-8').read()
tab=re.findall(r'\| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|',readme)
ok=True
for (n,a,b,c),s in zip(tab,p['sizes']):
    t=s['times']; ok&=(int(n.replace(',',''))==s['n'] and abs(float(a)-t['rattle_fused_swiglu']['device_us_median'])<5e-5 and abs(float(b)-t['rattle_three_kernel']['device_us_median'])<5e-5 and abs(float(c)-t['pytorch_eager_swiglu']['device_us_median'])<5e-5)
print('README timing table == receipt medians:',ok,len(tab))
c=g['correctness']; recs=c['records']
print('cases',c['cases'],len(recs),'elements',c['elements'],sum(r['n'] for r in recs))
print('README numbers present:', all(s in readme for s in ['52 cases','221,923','1.9830712062685052e-05','1.7087899073334514e-06','08:59:50 UTC','2.14.1+cu132','13.2','71ea1ddbe75a0188c35e076e8449efca0b2b499dd8b058fb86023004c8c74c62']))
print('max_abs',max(r['fp64_error']['max_abs'] for r in recs),'max_rel',max(r['fp64_error']['max_relative'] for r in recs))
print('perf-phase extra checked values (equal to composition + allclose vs float32 torch silu):',sum(s['n'] for s in p['sizes']))
