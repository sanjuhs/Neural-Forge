"""Evaluate a packed image on development data or on a named locked split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from night_cost import estimate
from night_data import docs
from night_eval import evaluate
from night_model import Config, unpack


def score(trial, data, device, split, temperature=1.0):
    trial = Path(trial)
    data = Path(data)
    plan = json.loads((trial/'plan.json').read_text())
    cfg = Config(**plan['config'])
    image = (trial/'model.bin').read_bytes()
    decoder = (data/'decoder.bin').read_bytes()
    cost = estimate(cfg, len(decoder))
    if not cost['memory_ok'] or not any(s['target_met'] for s in cost['schedules']):
        raise ValueError("Over budget")
    net = unpack(cfg, image).to(device)
    dev = split == 'dev'
    stats = evaluate(net, docs(data, split), 16, temperature=temperature,
                     per_story=True, temperatures=(.85,.9,.95,1.05,1.1,1.15) if dev else ())
    stats.update(image_sha256=hashlib.sha256(image).hexdigest(),
                 decoder_sha256=hashlib.sha256(decoder).hexdigest(), split=split)
    (trial/'cost.json').write_text(json.dumps(cost, indent=2))
    (trial/(split+'.json')).write_text(json.dumps(stats, indent=2))
    print(trial.name, split, stats['bpc'], stats['bpb'], min(stats.get('calibration',[stats]),key=lambda r:r['bpc']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trial', type=Path)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--split', choices=('dev','canonical','fresh'), default='dev')
    p.add_argument('--temperature', type=float, default=1.)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    score(**vars(args))
