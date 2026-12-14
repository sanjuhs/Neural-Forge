"""Replay a diagnostic mixture from the observed and maximum log probabilities."""
import argparse
import tempfile
from pathlib import Path

import numpy as np

from lab.pool import report, SPLITS
from lab.replay import read
from lab.study import save
from night_data import digest

ANCHOR = 'fr3'
NEURAL = ['D82','a0','b0','c1','d0','d1','e0k8w140','ds0','ds4','dj0','dj1','dj2','fr0','gr0','fr3','gr3']


def archive(root, out):
    names = [*NEURAL,*read(root/'dev/cost.json')]
    data = {}
    for s in SPLITS:
        for n in names:
            path = root/s/(n+'.bin')
            data[s+'_'+n]=np.fromfile(path,dtype='<f4').reshape(-1,2)
    np.savez_compressed(out/'observations.npz',**data)
    save(out/'cost.json',read(root/'dev/cost.json'))
    result = report(root,NEURAL,ANCHOR)
    save(out/'pool.json',result)


def verify(root,out):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'data').symlink_to((root/'data').resolve(),target_is_directory=True)
        save(folder/'dev/cost.json',read(out/'cost.json'))
        expected=read(out/'pool.json')
        with np.load(out/'observations.npz',allow_pickle=False) as arrays:
            for name,checks in expected['streams'].items():
                for split in SPLITS:
                    (folder/split).mkdir(exist_ok=True)
                    path=folder/split/(name+'.bin')
                    arrays[split+'_'+name].astype('<f4').tofile(path)
                    if digest(path)!=checks[split]:
                        raise ValueError('Stream changed')
        actual=report(folder,NEURAL,ANCHOR)
        for mode in ['dev','tune']:
            for k,v in actual['pool']['scores'][mode].items():
                if abs(v-expected['pool']['scores'][mode][k])>1.e-9:
                    raise ValueError('Pool does not match')
            for name,x in actual['pairs'].items():
                if abs(x[mode]['adaptive']-expected['pairs'][name][mode]['adaptive'])>1.e-9:
                    raise ValueError('Pair does not match')
        print(actual['pool']['scores'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--create',action='store_true')
    args=p.parse_args()
    if args.create:
        archive(args.root,args.out)
    verify(args.root,args.out)
