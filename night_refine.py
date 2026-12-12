"""Make a bounded story-aligned hard-QAT continuation and compare its moving average."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from night_search import summary


def refine(a):
    started = time.monotonic()
    data = a.data
    calib = a.calibration
    parent = a.trial
    if parent.is_file():
        report = json.loads(parent.read_text())
        if len(report['promoted']) != 1:
            raise ValueError('Specify a single promoted parent')
        parent = parent.parent/(report['promoted'][0]+'p')
    plan = json.loads((parent/'plan.json').read_text())
    if plan.get('family','mqa')!='mqa' or not (parent/'done.json').exists():
        raise ValueError('Need a completed MQA parent')
    cfg = plan['config']
    meta = json.loads((data/'metadata.json').read_text())
    base = json.loads((calib/'metadata.json').read_text())
    if plan['data_hash'] != meta['sha256']['train.bin'] or any(
        meta['sha256'][k] != base['sha256'][k] for k in ('decoder.bin','dev.jsonl','tokenizer.json')
    ):
        raise ValueError('Inconsistent data bundles')
    output = a.out or parent.with_name(parent.name+'s')

    def call(script, *args):
        left = a.wall_seconds - (time.monotonic()-started)
        if left < 10:
            raise SystemExit('Reached local refinement time limit')
        subprocess.run([sys.executable,'-u',Path(__file__).with_name(script),*map(str,args)],
                       timeout=left,check=True)

    call('night_train.py','--data',data,'--parent',parent/'best.pt','--config',json.dumps(cfg),
         '--out',output,'--lr',a.lr,'--steps',a.steps,'--every',a.every,'--seed',a.seed,
         '--stories','--hard','--average',a.average)
    size = base['tokenizer_bytes']
    rows = [summary(parent,size)]
    for trial in [output, output.with_name(output.name+'avg')]:
        call('night_score.py',trial,'--data',calib)
        call('night_select.py',trial,'--mode','paged','--data',calib)
        rows.append(summary(trial,size))
    report = dict(parent=parent.name,rows=rows,
                  best=min((r for r in rows if r), key=lambda r:r['bpc'])['id'])
    (output/'refinement.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path,help='Training folder or a single-promotion search result JSON')
    p.add_argument('--out',type=Path)
    p.add_argument('--data',type=Path,default=Path('full'))
    p.add_argument('--calibration',type=Path,default=Path('data'))
    p.add_argument('--steps',type=int,default=7500)
    p.add_argument('--every',type=int,default=500)
    p.add_argument('--seed',type=int,default=187)
    p.add_argument('--lr',type=float,default=.00018)
    p.add_argument('--average',type=int,default=320)
    p.add_argument('--wall-seconds',type=int,required=True)
    a = p.parse_args()
    if a.average < 1:
        p.error('Positive average horizon required')
    refine(a)
