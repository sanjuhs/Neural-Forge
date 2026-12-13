"""Training-only dense teacher reference, with a bounded rolling cache and no sampler."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from night_data import docs
from night_eval import _finish, _phase, page_table
from night_model import Student, Config, rope


@torch.inference_mode()
def dense(model, ids):
    """Parallel version of the unquantized teacher with local visibility."""
    cfg = model.cfg
    b,t = ids.shape
    step = torch.arange(t,device=ids.device)
    phase = _phase(model,step,page_table(cfg).to(ids.device)).float()
    x = F.embedding(ids,model.table)*math.sqrt(cfg.width)
    age = step[:,None]-step[None,:]
    mask = (age>=0) & (age<cfg.context)
    for layer in model.blocks:
        z = F.linear(layer.pre(x),layer.qkv)
        z = z.view(b,t,cfg.heads+2,cfg.kv_dim).transpose(1,2)
        q,k,v = z.split((cfg.heads,1,1),dim=1)
        attention = F.scaled_dot_product_attention(rope(q,phase),rope(k,phase),v,
                                                     attn_mask=mask,enable_gqa=True)
        x = _finish(layer,x,attention)
    return F.linear(model.norm(x),model.table)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('teacher',type=Path)
    p.add_argument('--data',type=Path,default=Path('full'))
    p.add_argument('--device',default='cuda')
    a = p.parse_args()
    plan = json.loads((a.teacher/'plan.json').read_text())
    meta = json.loads((a.data/'metadata.json').read_text())
    if plan['family']!='teacher' or meta['sha256']['train.bin']!=plan['data_hash']:
        raise ValueError('Teacher checkpoint and matching corpus required')
    cfg = Config(**plan['config'])
    net = Student(cfg).eval().to(a.device)
    net.paged=True
    net.q=0.
    path = a.teacher/'best.pt'
    net.load_state_dict(torch.load(path,map_location=a.device,weights_only=True))
    records = sorted(docs(a.data),key=lambda r:len(r['ids']))
    bits=0.
    for i in range(0,len(records),8):
        rows = [torch.tensor(r['ids']) for r in records[i:i+8]]
        tokens = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True).to(a.device)
        logits = dense(net,tokens[:,:-1])
        loss = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten(),ignore_index=0,reduction='none')
        bits+=loss.double().sum().item()/math.log(2)
    chars=sum(r['chars'] for r in records)
    size=sum(r['bytes'] for r in records)
    report=dict(deployment_eligible=False,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                split='dev',bits=bits,bpc=bits/chars,bpb=bits/size,chars=chars,bytes=size,
                fp16_parameters_bytes=plan['parameters']*2,fp16_cache_bytes=4*cfg.depth*cfg.context*cfg.kv_dim,
                arithmetic="FP32 projections and KV, binary16 norms and phases. No calibration or suffix copy.")
    (a.teacher/'reference.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    main()
