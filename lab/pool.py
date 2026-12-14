"""Pair and pool diverse predictors on development and tuning text only."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from lab.data import rows
from lab.mix import group_fit, fit, measure, load
from lab.models import System
from lab.replay import read, evaluate
from lab.study import save
from lab.train import evaluate as simulate
from night_data import digest

SPLITS = ('dev','fit','tune')


def collect(root, name, floating=False):
    if floating:
        d = root/'archive'/name
        assert digest(d/'best.pt')==read(d/'complete')['best.pt']
        model = System(read(d/'plan.json')['plan'])
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True))
        model.harden(1.)
        for split in SPLITS:
            bpc,values = simulate(model,rows(root/'data',split),'cpu',tokens=4096)
            if split=='dev' and abs(bpc-read(d/'best.json')['bpc'])>.0001:
                raise ValueError(f'{name} CPU and GPU differ, CPU {bpc}')
            values.astype('<f4').tofile(root/split/(name+'.bin'))
    else:
        d = root/'fixed'/name
        kv = read(d/'deployment.json')['kv']
        for split in SPLITS:
            out = root/split/(name+'.bin')
            if split=='dev':
                shutil.copyfile(d/'integer.bin',out)
            else:
                evaluate(d,root/'data',split,root/'bin'/('probe'+str(kv)),out)
    print('prepared',name,flush=True)


def report(root, names, anchor):
    names = [*names,*read(root/'dev/cost.json')]
    if len(set(names))!=len(names) or anchor not in names:
        raise ValueError('Duplicate arm or missing anchor')
    n = sum(len(r['ids'])-1 for r in rows(root/'data','fit'))
    a = load(root/'fit',anchor,n)
    info = dict(anchor=anchor,pool=group_fit(root,names),pairs={},streams={})
    for name in names:
        info['streams'][name] = {s:digest(root/s/(name+'.bin')) for s in SPLITS}
        if name==anchor:
            continue
        b = load(root/'fit',name,n)
        g,c = fit(a,b),fit(a,b,False)
        info['pairs'][name] = dict(gate=g.tolist(),constant=int(c[0]),
            **{s:measure(root/s,root/'data',anchor,name,g,c) for s in ('dev','tune')})
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--floating',nargs='*',default=[])
    p.add_argument('--fixed',nargs='*',default=[])
    p.add_argument('--reuse',nargs='*',default=[])
    p.add_argument('--out',type=Path)
    p.add_argument('--anchor',default='D82')
    a=p.parse_args()
    for key in a.floating:
        collect(a.root,key,True)
    for key in a.fixed:
        collect(a.root,key)
    if a.out:
        save(a.out,report(a.root,[*a.reuse,*a.floating,*a.fixed],a.anchor))
