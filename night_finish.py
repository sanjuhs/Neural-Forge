"""Spend a bounded remaining training window on selected, already viable candidates."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from night_search import summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('parents',nargs='+',help='Glob patterns in the trial root')
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--data',type=Path,default=Path('full'))
    p.add_argument('--calibration',type=Path,default=Path('data'))
    p.add_argument('--wall-seconds',required=True,type=int)
    a=p.parse_args()
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',a.prefix):
        p.error('Invalid experiment name')
    cutoff = time.monotonic()+a.wall_seconds
    size = (a.calibration/'decoder.bin').stat().st_size
    source = json.loads((a.data/'metadata.json').read_text())['sha256']['train.bin']
    options = {}
    def consider(path):
        if not (path/'paged.json').is_file() or not (path/'best.pt').is_file():
            return
        plan = json.loads((path/'plan.json').read_text())
        c = plan['config']
        if c['embed_bits']!=4 or c['kv_dim']!=16 or plan['data_hash']!=source:
            return
        result = summary(path,size)
        if result:
            options[path.name] = result
    for pattern in a.parents:
        for trial in a.root.glob(pattern):
            consider(trial)
    if not options:
        raise ValueError('No eligible parent')
    def best():
        return min(options, key=lambda k:(options[k]['bpc'],k))
    def seconds(label):
        path = a.root/label
        plan = json.loads((path/'plan.json').read_text())
        if 'average_parent' in plan:
            path = a.root/plan['average_parent']
        final = json.loads((path/'curve.jsonl').read_text().splitlines()[-1])
        return final['elapsed']/final['step']
    def left():
        return cutoff-time.monotonic()
    def train(label,index,requested,lr,seed,horizon):
        # Reserve both time for measurement and margin for speed variability.
        step_limit = int((left()-65)/seconds(label)/1.22/500)*500
        n = min(step_limit,requested)
        if n<2500:
            return False
        out = a.root/(a.prefix+str(index))
        print('Refining',label,'for',n,'updates',flush=True)
        args = [sys.executable,'-u',Path(__file__).with_name('night_refine.py'),a.root/label,
                '--out',out,'--steps',n,'--every',500 if n<=10000 else 1000,
                '--average',horizon,'--lr',lr,'--seed',seed,'--data',a.data,
                '--calibration',a.calibration,'--wall-seconds',int(left())]
        subprocess.run(list(map(str,args)),timeout=left(),check=True)
        for t in (out,out.with_name(out.name+'avg')):
            consider(t)
        return True
    first = best()
    print('Candidates',options,flush=True)
    backup = first[:-3] if first.endswith('avg') else first+'avg'
    if train(first,0,7500,.00013,557,360):
        if backup in options and left() > 65+1.23*7500*seconds(backup):
            train(backup,1,7500,.00013,557,360)
        if left()>90:
            train(best(),2,30000,.00009,991,600)
    result = dict(first=first,best=best(),rows=options)
    (a.root/(a.prefix+'.result.json')).write_text(json.dumps(result,indent=2))
    print('After refinement',best(),options[best()]['bpc'],flush=True)


if __name__=='__main__':
    main()
