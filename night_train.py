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
import night_model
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


def sample_stories(tokens, starts, batch, idx, rng, burn):
    """Keep every scored transition inside one story. Sample starts and interior crops."""
    n = idx.numel()-1
    which = torch.randint(len(starts)-1, (batch, 1), device=tokens.device, generator=rng)
    first = starts[which]
    end = starts[which+1]
    # Full short stories. For long ones, reserve a third of draws for true BOS.
    excess = (end - first - 1 - n).clamp_min(0)
    offset = (torch.rand((batch, 1), device=tokens.device, generator=rng)*(excess+1)).long()
    offset[:batch//3] = 0
    pos = first + offset + idx
    seq = tokens[torch.minimum(pos, end-1)].long()
    invalid = (pos[:,1:] >= end) | ((offset != 0) & (idx[:-1] < burn))
    return seq[:,:-1], seq[:,1:].masked_fill(invalid, -100)


def train(a):
    start = time.time()
    family = night_model
    if a.family == 'ema':
        import ema_model
        family = ema_model
    if not a.hard and (a.ramp <= 0 or a.burn < 0 or a.burn + a.ramp > 1):
        raise ValueError("QAT schedule must finish with hard weights")
    if min(a.steps, a.batch_tokens, a.every) < 1:
        raise ValueError("Empty training plan")
    cfg = family.Config(**json.loads(a.config))
    meta = json.loads((a.data/'metadata.json').read_text())
    memory = cfg.budget(meta['tokenizer_bytes'])
    cost = screen(memory['rom_bytes'], memory['sram_bytes'])
    reference = a.family == 'teacher'
    if reference and (a.hard or a.teacher):
        raise ValueError('Teacher is a floating-point training reference')
    if a.average and (a.family != 'mqa' or a.average < 1 or
                      a.out.with_name(a.out.name+'avg').exists()):
        raise ValueError('Averaging needs a positive horizon and a new sibling directory')
    if (not reference and not cost['memory_ok']) or cfg.vocab != meta['vocab']:
        raise ValueError((cfg, cost))
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    gpu = a.device == 'cuda'
    net = family.Student(cfg).to(a.device)
    if a.parent:
        net.load_state_dict(torch.load(a.parent, weights_only=True, map_location=a.device))
    teacher = None
    if a.teacher:
        from night_teacher import load_teacher, distill
        teacher = load_teacher(a.teacher, a.device, cfg, meta['sha256']['train.bin'])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.04, betas=(.9,.95), fused=gpu)
    raw = np.fromfile(a.data/'train.bin', dtype='<u2')
    if len(raw) != meta['train_tokens'] or raw[0] != 0:
        raise ValueError('Incomplete token stream')
    if a.stories:
        starts = torch.from_numpy(np.append(np.flatnonzero(raw == 0), len(raw))).to(a.device)
    tokens = torch.from_numpy(raw.astype('int32')).to(a.device)
    del raw
    n = cfg.context
    batch = max(1, a.batch_tokens//n)
    idx = torch.arange(n+1, device=a.device)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    dev = docs(a.data)
    plan = dict(vars(a), config=asdict(cfg), device_name=torch.cuda.get_device_name() if gpu else 'cpu',
                torch=torch.__version__, data_hash=meta['sha256']['train.bin'], budget=cost, memory=memory,
                source={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                        for f in ['night_model.py','night_train.py'] + (['ema_model.py'] if a.family == 'ema' else []) + (['night_teacher.py'] if a.teacher else [])})
    if reference:
        plan.update(deployment_eligible=False, budget=None, memory=None,
                    parameters=sum(p.numel() for p in net.parameters()))
    if a.teacher:
        plan['teacher_sha256'] = hashlib.sha256((a.teacher/'best.pt').read_bytes()).hexdigest()
    write(a.out/'plan.json', json.dumps(plan, default=str, indent=2).encode())
    print(a.out, cfg, 'training-only teacher' if reference else cost, flush=True)
    best = float('inf')
    averaged = None
    samples = 0
    warm = min(300, max(1, a.steps//20))
    scored = torch.zeros((), dtype=torch.long, device=a.device)
    step_start = time.monotonic()
    for i in range(1,a.steps+1):
        p = i/a.steps
        net.q = 0. if reference else 1. if a.hard else min(1.,max(0.,(p-a.burn)/a.ramp))
        lr = a.lr * min(1.,i/warm) * (.1 + .9 * (.5+.5*math.cos(math.pi*p)))
        opt.param_groups[0]['lr'] = lr
        if a.stories:
            inputs, targets = sample_stories(tokens, starts, batch, idx, rng, min(32,n//4))
            scored += (targets != -100).sum()
        else:
            indices = torch.randint(len(tokens)-n, (batch,1), generator=rng, device=a.device)
            seq = tokens[indices+idx].long()
            inputs, targets = seq[:,:-1], seq[:,1:]
            scored += batch*n
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            logits = net(inputs)
            if teacher is None:
                loss = F.cross_entropy(logits.flatten(0,1),targets.flatten())
            else:
                with torch.no_grad():
                    guidance = teacher(inputs)
                loss = distill(logits, guidance, targets, a.alpha, a.temperature)
                del guidance
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if a.average and net.q == 1. and (i % 16 == 0 or i == a.steps):
            # Smooth the latent float weights, then quantize once at export.
            # Only sample hard-QAT steps. The ordinary checkpoint is untouched.
            with torch.no_grad():
                if averaged is None:
                    averaged = [p.detach().clone() for p in net.parameters()]
                else:
                    torch._foreach_lerp_(averaged, list(net.parameters()), 1.-math.exp(-(i-last_average)/a.average))
                samples += 1
                last_average = i
        if i in (1, 50) or i%a.every==0 or i==a.steps:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError('non-finite training loss')
            q = net.q
            net.q = 0. if reference else 1.
            score = proxy(net,dev,a.device)
            net.q = q
            if not math.isfinite(score):
                raise ValueError('non-finite validation loss')
            row = dict(step=i, tokens=i*batch*n, scored_targets=scored.item(), q=round(q,4), loss=round(loss_value,6),
                       grad_norm=round(norm.item(),4), proxy_bpc=round(score,7),
                       elapsed=round(time.time()-start,2),
                       effective_tps=round(i*batch*n/(time.monotonic()-step_start)))
            if score < best and (reference or q == 1.):
                best = score
                tmp = a.out/'checkpoint.tmp'
                torch.save(net.state_dict(),tmp)
                tmp.replace(a.out/'best.pt')
                if not reference:
                    write(a.out/'model.bin',family.pack(net))
                write(a.out/'best.json',json.dumps(row).encode())
            print(a.out.name,json.dumps(row),flush=True)
            with (a.out/'curve.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
    if averaged is not None:
        sibling = a.out.with_name(a.out.name+'avg')
        sibling.mkdir(exist_ok=False)
        with torch.no_grad():
            for param, value in zip(net.parameters(), averaged, strict=True):
                param.copy_(value)
        avg_score = proxy(net,dev,a.device)
        result = dict(plan, out=sibling, average_parent=a.out.name,
                      average_samples=samples, average_stride=16)
        write(sibling/'plan.json',json.dumps(result,default=str,indent=2).encode())
        torch.save(net.state_dict(),sibling/'best.pt')
        write(sibling/'model.bin',family.pack(net))
        write(sibling/'best.json',json.dumps(dict(row,proxy_bpc=avg_score)).encode())
        write(sibling/'done.json',json.dumps({'best_proxy_bpc':avg_score}).encode())
    write(a.out/'done.json',json.dumps({'best_proxy_bpc':best}).encode())


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--family',choices=['mqa','ema','teacher'],default='mqa')
    p.add_argument('--teacher',type=Path)
    p.add_argument('--alpha',type=float,default=.5)
    p.add_argument('--temperature',type=float,default=1.)
    p.add_argument('--average',type=int,default=0,help="EMA horizon in updates, zero disables export")
    p.add_argument('--stories',action='store_true',help="Sample a single story per crop, masking missing history")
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
