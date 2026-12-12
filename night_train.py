"""Run one bounded candidate. Always rank a fully quantized development pass."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from budget import screen
from night_model import Student, Config, pack
from night_data import docs


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


@torch.inference_mode()
def proxy(m, rows, device):
    """Fast dev screen, reset at every context boundary within a story."""
    m.eval()
    t = m.cfg.context
    seqs = [torch.tensor(r["ids"][i:i+t+1]) for r in rows for i in range(0, len(r["ids"])-1, t)]
    batches = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=-100)
    nats = 0
    for b in batches.to(device).split(128):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device=="cuda"):
            logits = m(b[:, :-1].clamp_min(0))
            nats += F.cross_entropy(logits.flatten(0,1), b[:, 1:].flatten(), reduction="sum").item()
    m.train()
    return nats / math.log(2) / sum(r['chars'] for r in rows)


def train(a):
    start = time.time()
    cfg = Config(**json.loads(a.config))
    meta = json.loads((a.data/'metadata.json').read_text())
    memory = cfg.budget(meta['tokenizer_bytes'])
    cost = screen(memory['rom_bytes'], memory['sram_bytes'])
    if not cost['memory_ok'] or cfg.vocab != meta['vocab']:
        raise ValueError((cfg, cost))
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    gpu = a.device == 'cuda'
    net = Student(cfg).to(a.device)
    if a.parent:
        net.load_state_dict(torch.load(a.parent, weights_only=True, map_location=a.device))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.04, betas=(.9,.95), fused=gpu)
    tokens = torch.from_numpy(np.fromfile(a.data/'train.bin', dtype='<u2').astype('int32')).to(a.device)
    n = cfg.context
    batch = max(1, a.batch_tokens//n)
    idx = torch.arange(n+1, device=a.device)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    dev = docs(a.data)
    plan = dict(vars(a), config=asdict(cfg), device_name=torch.cuda.get_device_name() if gpu else 'cpu',
                torch=torch.__version__, data_hash=meta['sha256']['train.bin'], budget=cost, memory=memory,
                source={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                        for f in ['night_model.py','night_train.py']})
    write(a.out/'plan.json', json.dumps(plan, default=str, indent=2).encode())
    print(a.out, cfg, cost, flush=True)
    best = float('inf')
    warm = min(300, max(1, a.steps//20))
    step_start = time.monotonic()
    for i in range(1,a.steps+1):
        p = i/a.steps
        net.q = 1. if a.hard else min(1.,max(0.,(p-a.burn)/a.ramp))
        lr = a.lr * min(1.,i/warm) * (.1 + .9 * (.5+.5*math.cos(math.pi*p)))
        opt.param_groups[0]['lr'] = lr
        indices = torch.randint(len(tokens)-n, (batch,1), generator=rng, device=a.device)
        seq = tokens[indices+idx].long()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            logits = net(seq[:,:-1])
            loss = F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if i in (1, 50) or i%a.every==0 or i==a.steps:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError('non-finite training loss')
            q = net.q
            net.q = 1.
            score = proxy(net,dev,a.device)
            net.q = q
            if not math.isfinite(score):
                raise ValueError('non-finite validation loss')
            row = dict(step=i, tokens=i*batch*n, q=round(q,4), loss=round(loss_value,6),
                       grad_norm=round(norm.item(),4), proxy_bpc=round(score,7),
                       elapsed=round(time.time()-start,2),
                       effective_tps=round(i*batch*n/(time.monotonic()-step_start)))
            if score < best and q == 1.:
                best = score
                tmp = a.out/'checkpoint.tmp'
                torch.save(net.state_dict(),tmp)
                tmp.replace(a.out/'best.pt')
                write(a.out/'model.bin',pack(net))
                write(a.out/'best.json',json.dumps(row).encode())
            print(a.out.name,json.dumps(row),flush=True)
            with (a.out/'curve.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
    write(a.out/'done.json',json.dumps({'best_proxy_bpc':best}).encode())


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--config',default='{}')
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--parent',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--every',type=int,default=500)
    p.add_argument('--seed',type=int,default=23)
    p.add_argument('--batch-tokens',type=int,default=16384)
    p.add_argument('--burn',type=float,default=.25)
    p.add_argument('--ramp',type=float,default=.42)
    p.add_argument('--hard',action='store_true')
    p.add_argument('--lr',type=float,default=.002)
    return p


if __name__ == '__main__':
    train(parser().parse_args())
