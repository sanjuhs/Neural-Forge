"""Matched distillation arms after selecting one parent by development score."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from night_search import summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('full'))
    parser.add_argument('--calibration', type=Path, default=Path('data'))
    parser.add_argument('--wall-seconds', type=int, required=True)
    args = parser.parse_args()
    start = time.monotonic()

    def run(script, *options):
        remaining = args.wall_seconds - (time.monotonic()-start)
        if remaining < 30:
            raise SystemExit('Reached local search time limit')
        subprocess.run([sys.executable, '-u', Path(__file__).with_name(script), *map(str,options)],
                       check=True, timeout=remaining)

    job = json.loads(args.spec.read_text())
    for name in [job['teacher'],job['name'],*job['candidates'],*job.get('crop_control',[])]:
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_]*', name):
            raise ValueError('Invalid trial name')
    size = (args.calibration/'decoder.bin').stat().st_size
    rows = [summary(args.root/key,size) for key in job['candidates']
            if (args.root/key/'paged.json').exists()]
    choice = min((row for row in rows if row is not None),key=lambda r:r['bpc'])
    parent = args.root/choice['id']
    cfg = json.loads((parent/'plan.json').read_text())['config']
    teacher = args.root/job['teacher']
    checkpoint = parent/'best.pt'
    plan = dict(job=job, selected=choice, source=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    manifest = args.root/(job['name']+'.spec.json')
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError('Changed distillation plan or parent')
    manifest.write_text(json.dumps(plan,indent=2))
    print('Student parent', choice, flush=True)
    if 'crop_control' in job:
        origin, control = (args.root/t for t in job['crop_control'])
        shape = json.loads((origin/'plan.json').read_text())['config']
        if not (control/'done.json').exists():
            run('night_train.py','--out',control,'--data',args.data,'--seed',187,
                '--parent',origin/'best.pt','--config',json.dumps(shape),
                '--steps',5000,'--hard','--lr',0.00018,'--every',1000)
        if not (control/'dev.json').exists():
            run('night_score.py',control,'--data',args.calibration)
        if not (control/'paged.json').exists():
            run('night_select.py',control,'--data',args.calibration,'--mode','paged')
    if not (teacher/'done.json').exists():
        run('night_train.py','--family','teacher','--out',teacher,'--data',args.data,
            '--config',json.dumps(job['config']),*job['train'])

    results = []
    for i,seed in enumerate(job['seeds']):
        for mode in ('plain','kd'):
            child = args.root/(job['name']+str(i)+mode)
            extra = [] if mode == 'plain' else [
                '--teacher',teacher,'--alpha',job['alpha'],'--temperature',job['temperature']]
            if not (child/'done.json').exists():
                run('night_train.py','--out',child,'--data',args.data,'--seed',seed,
                    '--parent',checkpoint,'--config',json.dumps(cfg),*job['student'],*extra)
            for path in [child,child.with_name(child.name+'avg')]:
                if not path.exists():
                    continue
                if not (path/'dev.json').exists():
                    run('night_score.py',path,'--data',args.calibration)
                if not (path/'paged.json').exists():
                    run('night_select.py',path,'--data',args.calibration,'--mode','paged')
                results.append(summary(path,size))
            (args.root/(job['name']+'.rows.json')).write_text(json.dumps(results,indent=2))
    (args.root/(job['name']+'.result.json')).write_text(json.dumps(results,indent=2))
    print(results,flush=True)


if __name__ == '__main__':
    main()
