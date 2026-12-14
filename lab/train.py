"""Train one predictor. Validation is always a cold start with complete stories."""
from pathlib import Path
from dataclasses import asdict
import argparse, copy, hashlib, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from night_train import sample_stories, write
from night_data import docs, digest
from night_model import pack
from lab.models import System
from lab import fsm,delta


@torch.no_grad()
def evaluate(model, records, device, tokens=8192):
    model.eval()
    model.harden(1.)
    order=sorted(range(len(records)),key=lambda i:len(records[i]['ids']))
    stats=[None]*len(records)
    i=0
    while i<len(order):
        batch=order[i:i+max(1,min(32,tokens//len(records[order[i]]['ids'])))]
        seqs=[torch.as_tensor(records[j]['ids']) for j in batch]
        ids=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True).to(device)
        logits=model(ids[:,:-1]).float()
        target=ids[:,1:]
        logp=F.log_softmax(logits,dim=-1)
        true=logp.gather(2,target.unsqueeze(-1)).squeeze(-1)
        peak=logp.amax(-1)
        obs=torch.stack([true,peak],-1).cpu().numpy()
        for j,x in zip(batch,obs):
            stats[j]=x[:len(records[j]['ids'])-1]
        i+=len(batch)
    values=np.concatenate(stats)
    loss=-values[:,0].sum(dtype=np.float64)/math.log(2)/sum(r['chars'] for r in records)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite evaluation")
    return float(loss),values


def load_train(data,device):
    meta=json.loads((data/'metadata.json').read_text())
    if meta['sha256']['train.bin']!='723aa18148e11d416b331561b7b2ad3a0758800011c7ed358ffd6b69f3fe2c11':
        raise ValueError('wrong training stream')
    raw=np.memmap(data/'train.bin',dtype='<u2',mode='r')
    if len(raw)!=meta['train_tokens'] or raw[0]!=0:
        raise ValueError('wrong stream length')
    starts=torch.from_numpy(np.append(np.flatnonzero(raw==0),len(raw))).to(device)
    return torch.from_numpy(raw.astype('int32')).to(device),starts,docs(data),meta


def train(plan, out, corpus, basepath, device='cuda', deadline=None):
    begin=time.time()
    out.mkdir(parents=True,exist_ok=False)
    tokens,starts,dev,meta=corpus
    seed=plan['seed']
    torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed)
    base=None
    if plan.get('transfer'):
        if digest(basepath)!='62ec7363d74d6382be6c6153bd36915e9560f24505e7f9f7cdb8e9b5af3edc07':
            raise ValueError('unexpected D82 weights')
        base=torch.load(basepath,weights_only=True,map_location='cpu')
    # Freeze the packed codes of a newly learned backbone for scale adaptation.
    if plan.get('source'):
        if base is not None or not plan.get('scale'):
            raise ValueError('Source must be a learned, unscaled backbone')
        src=torch.load(out.parent/plan['source']/'best.pt',map_location='cpu',weights_only=True)
        base={k[4:]:v for k,v in src.items() if k.startswith('net.')}
    model=System(plan,base).to(device)
    if plan.get('source') and model.side is not None:
        state={k[5:]:v for k,v in src.items() if k.startswith('side.')}
        if state:
            model.side.load_state_dict(state)
    teacher=None
    if plan.get('alpha'):
        from night_teacher import load_teacher,distill
        path=Path(plan.get('teacher','Bteacher'))
        teacher=load_teacher(path,device,model.cfg,meta['sha256']['train.bin'])
        if plan.get('crop',plan['context'])>teacher.cfg.context:
            raise ValueError('Teacher sees too short a prefix')
    if plan.get('parent'):
        model.load_state_dict(torch.load(out.parent/plan['parent']/'best.pt',map_location=device,weights_only=True))
    avg=copy.deepcopy(model).requires_grad_(False)
    groups=[]
    for module,lr in ((model.net,plan['lr']),(model.side,plan.get('side_lr',.003))):
        if module is not None and any(p.requires_grad for p in module.parameters()):
            groups.append(dict(params=list(module.parameters()),peak=lr))
    opt=torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.04,fused=device=='cuda')
    steps=plan['steps']
    length=plan.get('crop',plan['context'])
    batch=plan['tokens']//length
    idx=torch.arange(length+1,device=device)
    warm=max(1,min(500,steps//16))
    average=plan.get('average',500)
    log=dict(plan=plan,config=asdict(model.cfg),stream=meta['sha256']['train.bin'],
             torch=torch.__version__,device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
             source={p:digest(Path(p)) for p in ['lab/models.py','lab/train.py','lab/delta.py','lab/fsm.py',
                                                   'night_model.py','night_eval.py','night_train.py']})
    if plan.get('scale'):
        from lab.scale import pack as export
        log['source']['lab/scale.py']=digest(Path('lab/scale.py'))
    else:
        export=pack
    if teacher:
        log['teacher_sha256']=digest(path/'best.pt')
        log['source']['night_teacher.py']=digest(Path('night_teacher.py'))
    if plan.get('scale') in ('sparse','swap'):
        from lab.refine import pack as export,edits
        log['source']['lab/refine.py']=digest(Path('lab/refine.py'))
    if plan['variant'] in ('slow128','mixed128','slow8','slowpair8'):
        from lab.slow import prior_path
        log['source']['lab/slow.py']=digest(Path('lab/slow.py'))
        log['prior_sha256']=digest(prior_path())
    if plan['variant'] in ('margin','clearance'):
        log['source']['lab/faststate.py']=digest(Path('lab/faststate.py'))
        log['source']['lab/gate.py']=digest(Path('lab/gate.py'))
    if plan['variant'] in ('keycount','writecount'):
        log['source']['lab/memory.py']=digest(Path('lab/memory.py'))
    if plan['variant'] in ('cast','dialog'):
        log['source']['lab/role_net.py']=digest(Path('lab/role_net.py'))
    if plan['variant'] in ('agecount','agecopy'):
        log['source']['lab/faststate.py']=digest(Path('lab/faststate.py'))
    write(out/'plan.json',json.dumps(log,indent=2).encode())
    best=float('inf')
    count=torch.zeros((),device=device,dtype=torch.long)
    last=0
    for step in range(1,steps+1):
        model.train()
        p=step/steps
        q=1. if plan.get('hard') else min(1.,max(0.,(p-.20)/.42))
        model.harden(q)
        mult=min(1.,step/warm)*(.55+.45*math.cos(math.pi*p))
        for g in opt.param_groups:
            g['lr']=g['peak']*mult
        x,y=sample_stories(tokens,starts,batch,idx,rng,min(32,length//4))
        count+=(y!=-100).sum()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            scores=model(x)
            if teacher:
                with torch.no_grad():
                    labels=teacher(x)
                loss=distill(scores,labels,y,plan['alpha'],plan.get('temp',1.))
            else:
                loss=F.cross_entropy(scores.flatten(0,1),y.flatten())
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if q==1 and (step%16==0 or step==steps):
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()),list(model.parameters()),1.-math.exp(-(step-last)/average) if last else 1.)
            last=step
        final=step==steps or (deadline and step%50==0 and time.time()>=deadline)
        if step in (1,100) or step%plan['every']==0 or final:
            entry=dict(step=step,draws=batch*length*step,targets=count.item(),loss=loss.item(),
                       norm=norm.item(),q=q,elapsed=round(time.time()-begin,3))
            if not math.isfinite(entry['loss']+entry['norm']):
                raise ValueError('unstable gradient')
            if q==1 or final:
                for label,net in [('raw',model),('avg',avg)]:
                    if label=='avg' and not last:continue
                    bpc,obs=evaluate(net,dev,device)
                    entry[label]=bpc
                    if bpc<best:
                        best=bpc
                        if plan.get('scale') in ('swap','sparse'):
                            entry[label+'_edits']=edits(net.net)
                        torch.save(net.state_dict(),out/'tmp.pt')
                        (out/'tmp.pt').replace(out/'best.pt')
                        write(out/'dev.bin',obs.astype('<f4').tobytes())
                        if net.side:
                            blob=fsm.pack(net.side) if plan['variant'] in fsm.VARIANTS else net.side.pack()
                            write(out/'side.bin',blob)
                        if net.net and plan['variant'] not in delta.VARIANTS:
                            write(out/'model.bin',export(net.net))
                        write(out/'best.json',json.dumps(dict(step=step,source=label,bpc=best)).encode())
            print(out.name,json.dumps(entry),flush=True)
            with (out/'curve.jsonl').open('a') as f:
                print(json.dumps(entry),file=f)
        if final:
            break
    write(out/'done.json',json.dumps(dict(step=step,elapsed=time.time()-begin,bpc=best),allow_nan=False).encode())
    return best


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--base',type=Path,default=Path('results/overnight/primary/weights.pt'))
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    train(json.loads(args.spec.read_text()),args.out,load_train(args.data,args.device),args.base,args.device)
