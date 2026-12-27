# SPDX-License-Identifier: Apache-2.0
"""Preallocated, matched, warm benchmark. Three passes in different shape orders."""
import json, argparse, math, statistics, random
from pathlib import Path
from qualify import measure, Driver, ROOT, torch, require, check

WIDTHS=[1,7,16,31,32,33,48,64]
CHOICES=['joint','new_pair','torch_pair','v1_pair']


def summarise(runs):
    times={}
    for n in WIDTHS:
        tables=[next(row for row in r if row['columns']==n)['median_us'] for r in runs]
        times[n]={k:statistics.median(x[k] for x in tables) for k in tables[0]}
    total={k:sum(t[k] for t in times.values()) for k in CHOICES}
    ranking=[dict(path=k,total_us=round(total[k],5),index=round(100*min(total.values())/total[k],2),
                  vs_v1=round(total['v1_pair']/total[k],4),vs_torch=round(total['torch_pair']/total[k],4))
             for k in sorted(CHOICES,key=total.get)]
    return dict(ranking=ranking,median_us=times)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('legacy')
    args=parser.parse_args()
    driver=Driver(args.legacy)
    out=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,driver=driver.version,
             seeds=[101,202,303],trials=13,reps=80,runs=[])
    try:
        out['accuracy']=check(driver)
        print(out['accuracy'],flush=True)
        for seed in out['seeds']:
            torch.manual_seed(seed)
            order=WIDTHS.copy()
            random.Random(seed).shuffle(order)
            measure(driver,32,trials=4,reps=240)
            run=[measure(driver,n,trials=out['trials'],reps=out['reps']) for n in order]
            out['runs'].append(run)
            print(seed,next(row for row in run if row['columns']==32)['median_us'],flush=True)
        out['modules']=driver.records
        out.update(summarise(out['runs']))
    finally:
        driver.close()
    print(out['ranking'],flush=True)
    (ROOT/'bench.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
