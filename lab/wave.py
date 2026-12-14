"""Run a list of experiments on one existing GPU. No resource management."""
import argparse, json, time, traceback, gc
from pathlib import Path
import torch
from lab.train import train, load_train

def initial(letter):
    def job(variant,n,lr,seed=377,context=144,tokens=8192,**kw):
        return dict(variant=variant,steps=n,lr=lr,seed=seed,context=context,tokens=tokens,
                    every=max(500,n//10),**kw)
    def residual(v,n=6000,**kw):
        return job(v,n,.00006,transfer=True,freeze=True,**kw)
    return {
      'a':[job('recurrent',32000,.0018),job('recurrent',12000,.00022,transfer=True,hard=True)],
      'b':[job('splice',20000,.00018,transfer=True,hard=True),job('splice',32000,.0018)],
      'c':[job('hybrid',20000,.00025,transfer=True,hard=True),job('hybrid',32000,.0018)],
      'd':[job('bank128',25000,.003,solo=True,side_lr=.003),residual('latch8'),residual('pair8'),
           job('bank128',16000,.001,solo=True,seed=911,side_lr=.001)],
      'e':[residual('counts',5000,side_lr=.006,hard=True),residual('pair8',8000,context=128,seed=911),
           residual('latch8',8000,context=128,seed=911),job('counts',15000,.00005,transfer=True,hard=True)],
      'f':[job('plain',12000,.00004,context=180,transfer=True,kv=6,hard=True),
           job('plain',20000,.00012,context=180,transfer=True,kv=6,hard=True)],
      'g':[job('plain',12000,.00004,context=144,transfer=True,kv=8,hard=True),
           job('plain',20000,.00012,context=144,transfer=True,kv=8,hard=True)],
      'h':[job('plain',90000,.0018,context=180,kv=6,tokens=16384,average=900,seed=91)]
    }[letter]

def run_wave(items,data,root,base,deadline):
    corpus=load_train(data,'cuda')
    for name,plan in items.items():
        if deadline and time.time()>=deadline-60:
            break
        path=root/name
        if (path/'done.json').exists():continue
        try:
            train(plan,path,corpus,base,deadline=deadline)
        except Exception:
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec')
    p.add_argument('--deadline',type=int)
    p.add_argument('--base',type=Path,default=Path('base.pt'))
    p.add_argument('--data',type=Path,default=Path('full'))
    p.add_argument('--root',type=Path,default=Path('runs'))
    a=p.parse_args()
    items={a.spec+str(i):v for i,v in enumerate(initial(a.spec))} if len(a.spec)==1 else json.loads(Path(a.spec).read_text())
    run_wave(items,a.data,a.root,a.base,a.deadline)
