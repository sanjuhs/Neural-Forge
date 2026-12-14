"""Describe where the frozen predictor wins or loses bits on development text."""
from pathlib import Path
import argparse
import math
import tempfile
import numpy as np
from lab.data import rows
from lab.replay import read, evaluate
from lab.study import check, save
from night_data import digest


def compare(records, before, after, context):
    groups = {}
    cursor = 0
    for story in records:
        last = {}
        for i,target in enumerate(story['ids'][1:],start=1):
            age = i-last[target] if target in last else None
            last[target] = i
            history = ('new' if age is None else 'inside' if age<=context else
                       'beyond' if age<=382 else 'older')
            position = 'early' if i<=context else 'late'
            a,b = before[cursor],after[cursor]
            for key in ('all',position,history):
                sample = groups.setdefault(key,[0,0.,0.])
                sample[0] += 1
                sample[1] += float(a)
                sample[2] += float(b)
            cursor += 1
    if cursor!=len(before) or cursor!=len(after):
        raise ValueError('Length mismatch')
    return {k:dict(targets=n,before_bits=a,after_bits=b,saved_bits=a-b,
                   savings_per_target=(a-b)/n) for k,(n,a,b) in groups.items()}


def profile(root,out):
    labels = check(out)
    records = rows(root/'data','dev')
    losses = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k,n in labels.items():
            d = out/k
            p = root/'fixed'/n/'integer.bin'
            if not p.exists():
                p = Path(tmp)/n
                kv = read(d/'deployment.json')['kv']
                evaluate(d,root/'data','dev',root/'bin'/('probe'+str(kv)),p)
            if digest(p)!=read(d/'integer.json')['trace_sha256']:
                raise ValueError('Development trace differs')
            losses[k] = -np.fromfile(p,'<f4').reshape(-1,2)[:,0].astype('f8')/math.log(2)
    return {k:compare(records,losses['control'],v,read(out/k/'deployment.json')['config']['context'])
            for k,v in losses.items() if k!='control'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    save(a.out/'development_groups.json',profile(a.root,a.out))
