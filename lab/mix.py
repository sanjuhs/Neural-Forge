"""P10. Fit a causal confidence gate, and compare it to an impossible selector."""
from pathlib import Path
import argparse, json, math
import numpy as np

from budget import screen
from lab.data import rows

# Log probability of the most likely token, in nats. No labels in the features.
CUTS=np.array([-4,-3,-2,-1.25,-.7,-.3,-.08])

def load(folder,name,n):
    obs=np.fromfile(folder/(name+'.bin'),'<f4').reshape(-1,2).astype(float)
    if (len(obs)!=n or not np.all(np.isfinite(obs)) or np.any(obs[:,0]>obs[:,1]+1e-6)
        or np.any(obs[:,1]>1e-6)):
        raise ValueError('Bad observation stream '+name)
    return obs

def bin_id(a,b):
    return np.searchsorted(CUTS,a[:,1])*8+np.searchsorted(CUTS,b[:,1])

def fit(a,b,adaptive=True):
    # Maximize sum log((1-w)*p + w*q) in each bin with a small penalty
    # for moving away from the neural predictor. The denominator is positive.
    bins=bin_id(a,b) if adaptive else np.zeros(len(a),dtype=int)
    p,q=np.exp(a[:,0]),np.exp(b[:,0])
    lo,hi=np.zeros(64),np.ones(64)
    for _ in range(18):
        w=(lo+hi)*.5
        m=(1-w[bins])*p+w[bins]*q
        slope=np.bincount(bins,(q-p)/m,minlength=64)-2/(1-w)
        lo=np.where(slope>0,w,lo)
        hi=np.where(slope>0,hi,w)
    result=np.rint(255*lo).astype(int)
    if not adaptive:result[:]=result[0]
    return result


def combine(a,b,gate):
    # Compute only the target probability of the normalized mixture.
    w=gate[bin_id(a,b)]/255.
    return np.log((1-w)*np.exp(a[:,0])+w*np.exp(b[:,0]))


def measure(folder, data, name, expert, table, constant):
    records=rows(data,folder.name)
    n=sum(len(r['ids'])-1 for r in records)
    chars=sum(r['chars'] for r in records)
    a,b=load(folder,name,n),load(folder,expert,n)
    u,v=a[:,0],b[:,0]
    def bpc(x):return -x.sum()/math.log(2)/chars
    return dict(base=bpc(u),alone=bpc(v),oracle=bpc(np.maximum(u,v)),constant=bpc(combine(a,b,constant)),
                adaptive=bpc(combine(a,b,table)),correlation=np.corrcoef(u,v)[0,1],
                expert_higher=int((v>u).sum()),targets=n)


def group_fit(root,names):
    # Diagnostic only. The whole pool is much larger than the chip.
    allp={}
    for split in ('fit','dev','tune'):
        rec=rows(root/'data',split)
        n=sum(len(r['ids'])-1 for r in rec)
        allp[split]=np.stack([load(root/split,k,n)[:,0] for k in names],axis=1)
    x=np.exp(allp['fit'])
    w=np.ones(len(names))/len(names)
    for _ in range(96):
        w*=((1/(x@w))@x)/len(x)
        w/=w.sum()
    # An adaptive alternative updates from the previous observed token only.
    summary={}
    for split in ('dev','tune'):
        rec=rows(root/'data',split)
        chars=sum(r['chars'] for r in rec)
        p=np.exp(allp[split])
        uniform=np.ones_like(w)/len(w)
        # Keep every arm alive. A fixed-share posterior forgets at 1/32.
        prior=.995*w+.005*uniform
        cursor=0
        total=0.
        for r in rec:
            current=prior.copy()
            for _ in r['ids'][1:]:
                posterior=current*p[cursor]
                likelihood=posterior.sum()
                total-=math.log2(likelihood)
                current=posterior*((31/32)/likelihood)+prior/32
                cursor+=1
        summary[split]=dict(adaptive=total/chars, constant=-np.log2(p@w).sum()/chars,
                            oracle=-np.log2(p.max(1)).sum()/chars)
    return dict(deployable=False,weights=dict(zip(names,w)),scores=summary)


def study(root,bases):
    data=root/'data'
    costs=json.loads((root/'dev/cost.json').read_text())
    n=sum(len(r['ids'])-1 for r in rows(data,'fit'))
    result=[]
    for name in bases:
        a=load(root/'fit',name,n)
        for expert,c in costs.items():
            b=load(root/'fit',expert,n)
            gate,constant=fit(a,b),fit(a,b,False)
            # Four-engine baseline. Allow a separate 4 KiB int16 expert score vector,
            # a 64-byte gate and 64 bytes for bin thresholds and control.
            rom,ram,ticks={'D82':(1171401,30976,364119),'D82w108':(1170249,24496,330099)}[name]
            hw=screen(rom+4096+128+c['rom_bytes'],ram+4096+c['sram_bytes'],ticks+12544+c['cycles'])
            result.append(dict(base=name,expert=expert,gate=gate.tolist(),constant=int(constant[0]),cost=hw,
                          **{s:measure(root/s,data,name,expert,gate,constant) for s in ('dev','tune')}))
    return dict(pairs=result,pool=group_fit(root,['D82',*costs]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('bases',nargs='+')
    a=p.parse_args()
    result=study(a.root,a.bases)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result['pairs']:
        v=r['dev']
        print(r['base'],r['expert'],*[round(v[k],6) for k in ('alone','correlation','oracle','adaptive')],
              round(r['tune']['adaptive']-r['tune']['base'],6),r['cost']['memory_ok'] and r['cost']['cycles_ok'])
