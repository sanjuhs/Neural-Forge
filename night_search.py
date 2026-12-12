"""Bounded multi-fidelity search. No provider calls or access to final scores."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from night_integer import schedule
from night_model import Config


def cost(cfg, decoder, copy=True):
    timing = schedule(cfg, decoder, paged=True, copy=copy)
    if timing["memory_ok"]:
        for row in timing['schedules']:
            if row['target_met']:
                return {**{k: timing[k] for k in ('rom_banks','sram_banks','macro_mm2','rom_bytes','sram_bytes')},
                        'engines':row['engines'], 'cycles':row['scheduled_cycles']}
    return None


def summary(folder, decoder):
    cfg = Config(**json.loads((folder/'plan.json').read_text())['config'])
    selected = json.loads((folder/'paged.json').read_text())
    feasible = []
    for variant in selected['candidates']:
        budget = cost(cfg, decoder, variant['copy'])
        if budget:
            feasible.append(dict(id=folder.name, bpc=variant['bpc'], bpb=variant['bpb'],
                                 copy=variant['copy'], **budget))
    return min(feasible, key=lambda r:r['bpc'], default=None)


def frontier(rows):
    keys = ('bpc','rom_banks','sram_banks','engines','cycles')
    def dominates(left, right):
        return (all(left[k] <= right[k] for k in keys)
                and any(left[k] < right[k] for k in keys))
    return sorted([x for x in rows if not any(dominates(y,x) for y in rows)], key=lambda r:r['bpc'])


def promotions(rows, n):
    """Promote best BPC first. Preserve a lower bank or engine count if possible."""
    choices = frontier(rows)
    if len(choices) < 2 or n < 2:
        return choices[:n]
    best = choices[0]
    smaller = [r for r in choices[1:] if any(r[k]<best[k] for k in ('rom_banks','sram_banks','engines'))]
    if smaller:
        other = smaller[0]
        choices.remove(other)
        choices.insert(1, other)
    return choices[:n]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path)
    p.add_argument('--family',choices=['mqa','ema'],default='mqa')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--calibration',type=Path,default=Path('data'))
    p.add_argument('--data',type=Path,default=Path('full'))
    p.add_argument('--wall-seconds',type=int,required=True)
    a = p.parse_args()
    jobs = json.loads(a.spec.read_text())
    a.root.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    decoder = (a.calibration/'decoder.bin').stat().st_size
    def invoke(script, *args):
        left = a.wall_seconds-(time.monotonic()-start)
        if left<20:
            raise SystemExit("Reached local search time limit")
        subprocess.run([sys.executable,'-u',Path(__file__).with_name(script),*map(str,args)],
                       check=True,timeout=left)
    if a.family == 'ema':
        from ema_model import Config as Design
        from ema_score import estimate
    else:
        Design = Config
    def run(label, cfg, options):
        assert re.fullmatch('[A-Za-z][0-9a-zA-Z_]*',label)
        path = a.root/label
        if a.family == 'ema':
            schedule = estimate(cfg,decoder,calibrated=True,suffix=True)
            valid = schedule['memory_ok'] and any(s['target_met'] for s in schedule['schedules'])
        else:
            valid = cost(cfg,decoder,False) is not None
        if not valid:
            print(label, "did not fit at any engine count", flush=True)
            return None
        if not (path/'done.json').exists():
            invoke('night_train.py','--family',a.family,'--config',json.dumps(asdict(cfg)),'--data',a.data,
                   '--out',path,*options)
        else:
            plan = json.loads((path/'plan.json').read_text())
            if Design(**plan['config']) != cfg:
                raise ValueError("Existing job has a different configuration")
        if a.family == 'ema':
            if not (path/'dev.json').exists():
                invoke('ema_score.py',path,'--data',a.calibration,'--adapt','--device','cuda')
            result = json.loads((path/'dev.json').read_text())
            best = min(('bpc','calibrated_bpc','copy_bpc'),key=result.get)
            choice = {'bpc':'raw','calibrated_bpc':'calibrated','copy_bpc':'copy'}[best]
            plan = json.loads((path/'ema_cost.json').read_text())[choice]
            timing = next(s for s in plan['schedules'] if s['target_met'])
            return dict(id=label, bpc=result[best], variant=choice, rom_banks=plan['rom_banks'],
                        sram_banks=plan['sram_banks'], engines=timing['engines'], cycles=timing['scheduled_cycles'])
        if not (path/'dev.json').exists():
            invoke('night_score.py',path,'--data',a.calibration)
        if not (path/'paged.json').exists():
            invoke('night_select.py',path,'--mode','paged','--data',a.calibration)
        return summary(path,decoder)
    manifest = a.root/(jobs['name']+'.spec.json')
    if manifest.exists() and json.loads(manifest.read_text()) != jobs:
        raise ValueError("Do not reuse an experiment name with a changed plan")
    manifest.write_text(json.dumps(jobs,indent=2))
    rows = []
    for label, values in jobs['configs'].items():
        r = run(label, Design(**values), jobs['screen'])
        if r:
            rows.append(r)
    if not rows:
        raise ValueError('No eligible candidates')
    picked = promotions(rows,jobs['promote'])
    for parent in picked:
        label = parent['id']
        cfg = Design(**jobs['configs'][label])
        options = list(jobs['continue'])
        if not jobs.get('restart',False):
            options += ['--hard','--parent',a.root/label/'best.pt']
        child = run(label+'p',cfg,options)
        if child:
            rows.append(child)
    report = dict(trials=rows, frontier=frontier(rows), promoted=[r['id'] for r in picked])
    (a.root/(jobs['name']+'.result.json')).write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == '__main__':
    main()
