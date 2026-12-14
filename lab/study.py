"""Compile the development ledger, freeze finalists and evaluate them without reranking."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import tempfile

import numpy as np

from lab.data import rows, RANGES
from lab.models import D82
from lab.replay import OLD, budget, read, evaluate
from night_data import digest
from night_effect import paired
from night_model import Config

OUT = Path('results/diversity')


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def side_digest(d):
    return digest(d/'side.bin') if (d/'side.bin').is_file() else None


def control(root):
    """Use the published D82 ROM and confirm its score in the new binary."""
    src = OLD/'primary'
    cfg = asdict(D82)
    d = root/'fixed/D82'
    d.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src/'fixed.bin', d/'fixed.bin')
    record = dict(name='D82', variant='plain', kv=8, config=cfg,
                  budget=budget(dict(variant='plain'), D82),
                  model_sha256=digest(src/'model.bin'), rom_sha256=digest(src/'fixed.bin'),
                  side_sha256=None, policy=read(src/'paged.json')['policy'])
    save(d/'deployment.json', record)
    report = evaluate(d,root/'data','dev',root/'bin/probe8', d/'integer.bin')
    if abs(report['bpc']-0.54492163)>1.e-7:
        raise ValueError('D82 drift')
    save(d/'integer.json', report)


def panel(root, name):
    d = root/'fixed'/name
    dep = read(d/'deployment.json')
    q = read(d/'integer.json')
    hw = dep['budget']
    if not hw['cycles_ok'] or not hw['memory_ok'] or hw['engines']>4:
        raise ValueError(name+' failed chip screen')
    if (q['split']!='dev' or dep['name']!=name or not math.isfinite(q['bpc'])
        or not q['rom_sha256']==dep['rom_sha256']==digest(d/'fixed.bin')
        or not q['side_sha256']==dep['side_sha256']==side_digest(d)
        or not q['split_sha256']==digest(root/'data/dev.jsonl')
        or q['trace_sha256']!=digest(d/'integer.bin')
        or sum(p.stat().st_size for p in (d/'fixed.bin',d/'side.bin') if p.exists())!=hw['rom_bytes']):
        raise ValueError(name+' invalid integer evidence')
    return dict(id=name, budget=hw, integer=q, eligible=True)


def record(root, name, strict=True):
    if name=='D82':
        return dict(**panel(root,name), relation='baseline', config=asdict(D82),
                    plan={'variant':'plain','kv':8,'context':144})
    trial = root/'archive'/name
    hashes = read(trial/'complete')
    for f,h in hashes.items():
        if f!='best.pt' or (trial/f).is_file():
            if digest(trial/f)!=h:
                raise ValueError('Changed artifact in '+name+' '+f)
    spec = read(trial/'plan.json')
    hw = budget(spec['plan'],Config(**spec['config']))
    r = dict(id=name, relation='train', **spec, budget=hw, hashes=hashes, eligible=False)
    if 'derived' in spec:
        r.update(relation=spec['derived']['operation'])
    else:
        end = read(trial/'done.json')
        last = json.loads((trial/'curve.jsonl').read_text().splitlines()[-1])
        best = read(trial/'best.json')
        if last['step']!=end['step'] or end['bpc']!=best['bpc'] or last['step']>spec['plan']['steps']:
            raise ValueError('Trial accounting mismatch')
        r.update(best=best, elapsed=end['elapsed'], steps=end['step'], draws=last['draws'],
                 targets=last['targets'], shortened=end['step']<spec['plan']['steps'])
    if (trial/'model.bin').is_file() and hw['memory_ok'] and hw['cycles_ok']:
        if strict or (root/'fixed'/name/'integer.json').exists():
            proof = panel(root,name)
            if proof['budget']!=hw:
                raise ValueError(name+' inconsistent budget')
            r.update(proof)
    return r


def collect(root, strict=True):
    done = sorted(p.parent.name for p in (root/'archive').glob('*/complete'))
    return [record(root, n, strict) for n in ['D82',*done]]


def choose(records):
    eligible = [r for r in records if r['eligible']]
    def sortkey(r):
        return r['integer']['bpc'],r['id']
    win = min(eligible,key=sortkey)
    options = [r for r in eligible if r['budget']['sram_banks']<win['budget']['sram_banks']
               and r['integer']['bpc']<=win['integer']['bpc']+.003]
    result = {'control':'D82','primary':win['id']}
    if options:
        eco = min(options,key=lambda r:(r['budget']['sram_banks'],*sortkey(r)))
        result['economy'] = eco['id']
    return result


def source_manifest():
    files = [Path(p) for p in ['lab/PROTOCOL.md','lab/study.py','lab/replay.py','lab/data.py',
                                'lab/streams.py','lab/build.sh','lab/probe.cpp','lab/codec.cpp',
                                'fixed/decoder.cpp','lab/fsm.hpp','lab/kv.hpp','lab/faststate.hpp',
                                'lab/role_net.hpp','lab/memory.hpp','lab/gate.hpp','night_effect.py','budget.py']]
    return {str(p):digest(p) for p in files}


def freeze(root, out):
    if (out/'freeze.json').exists():
        raise FileExistsError('Already frozen')
    records = collect(root)
    selected = choose(records)
    save(out/'manifest.json',read(root/'data/manifest.json'))
    ledger = out/'ledger.jsonl'
    ledger.write_text(''.join(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n' for r in records))
    options = {}
    for label, name in selected.items():
        src = root/'fixed'/name
        dest = out/label
        dest.mkdir(exist_ok=True, parents=True)
        for item in ['deployment.json','fixed.bin','side.bin','integer.json']:
            if (src/item).exists():
                shutil.copyfile(src/item,dest/item)
        options[label] = dict(name=name, deployment=digest(dest/'deployment.json'),
                              dev=digest(dest/'integer.json'))
    save(out/'freeze.json',dict(rule='lab/PROTOCOL.md', ledger=digest(ledger),
                                manifest=digest(out/'manifest.json'), source=source_manifest(),
                                choices=options))
    print(selected)


def check(out):
    frozen = read(out/'freeze.json')
    ledger = out/'ledger.jsonl'
    if (frozen['ledger']!=digest(ledger) or frozen['manifest']!=digest(out/'manifest.json')
        or frozen['source']!=source_manifest()):
        raise ValueError('Frozen experiment changed')
    choices = choose(list(map(json.loads,ledger.read_text().splitlines())))
    if choices!={k:v['name'] for k,v in frozen['choices'].items()}:
        raise ValueError('Selection changed')
    for label, item in frozen['choices'].items():
        d = out/label
        dep = read(d/'deployment.json')
        if (dep['name']!=item['name'] or digest(d/'deployment.json')!=item['deployment']
            or digest(d/'integer.json')!=item['dev'] or digest(d/'fixed.bin')!=dep['rom_sha256']
            or side_digest(d)!=dep['side_sha256']):
            raise ValueError('Image or configuration changed')
    return choices


def score(out, root, label, split):
    d = out/label
    dep = read(d/'deployment.json')
    exe = root/'bin'/('probe'+str(dep['kv']))
    records = rows(root/'data',split)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp)/'logp.bin'
        result = evaluate(d,root/'data',split,exe,trace)
        nll = -np.fromfile(trace,'<f4').reshape(-1,2)[:,0].astype('f8')
    manifest = read(out/'manifest.json')['splits'][split]
    if result['split_sha256']!=manifest['sha256']:
        raise ValueError('Unexpected story split')
    per_story = []
    pos = 0
    for r in records:
        count = len(r['ids'])-1
        per_story.append(dict(targets=count,chars=r['chars'],bytes=r['bytes'],
                              selected_nats=float(nll[pos:pos+count].sum())))
        pos += count
    rom = (d/'fixed.bin').read_bytes()
    if dep['side_sha256']:
        rom += (d/'side.bin').read_bytes()
    result.update(fixed_sha256=hashlib.sha256(rom).hexdigest(), range_nonempty=list(RANGES[split]),
                  config=dep['config'],kv=dep['kv'],per_story=per_story)
    save(d/(split+'.json'),result)
    return result


def compare(out):
    choices = check(out)
    for split in ('test','confirm'):
        results = {label:read(out/label/(split+'.json')) for label in choices}
        for k,r in results.items():
            dep = read(out/k/'deployment.json')
            if (r['rom_sha256']!=dep['rom_sha256'] or r['side_sha256']!=dep['side_sha256']
                or r['split_sha256']!=read(out/'manifest.json')['splits'][split]['sha256']
                or abs(sum(x['selected_nats'] for x in r['per_story'])/math.log(2)-r['bits'])>1e-6*r['bits']):
                raise ValueError('Inconsistent results')
        effects = {k:paired(results['control'],r) for k,r in results.items() if k!='control'}
        save(out/(split+'_effects.json'),effects)
        print(split,{label:r['bpc'] for label,r in results.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['control','rank','freeze','check','score','compare'])
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--jobs',type=int,default=3)
    args = p.parse_args()
    if args.action=='control':
        control(args.root)
    if args.action=='rank':
        print(choose(collect(args.root,False)))
    if args.action=='freeze':
        freeze(args.root,args.out)
    if args.action=='check':
        print(check(args.out))
    if args.action=='score':
        choices = check(args.out)
        with ThreadPoolExecutor(args.jobs) as pool:
            jobs = [pool.submit(score,args.out,args.root,label,split)
                    for split in ('test','confirm') for label in choices]
            for job in jobs:
                job.result()
    if args.action in ('score','compare'):
        compare(args.out)


if __name__=='__main__':
    main()
