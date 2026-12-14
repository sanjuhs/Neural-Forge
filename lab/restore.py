"""Recreate the published inference bytes from trainable weights on CPU."""
import argparse
from pathlib import Path
import hashlib, json

import torch

from lab.replay import OLD, read, budget, export
from lab.models import System
from lab import fsm
from night_data import digest


def restore(directory):
    spec = read(directory/'deployment.json')
    root = directory.parent
    key = spec['name']
    ledger = {e['id']:e for e in map(json.loads,(root/'ledger.jsonl').read_text().splitlines())}
    entry = ledger[key]
    source = ledger[entry['derived']['parent']] if 'derived' in entry else entry
    if source['id']=='D82':
        if digest(directory/'fixed.bin')!=digest(OLD/'primary/fixed.bin'):
            raise ValueError('Control mismatch')
        return dict(name=key,verified=True)
    checkpoint = root/'checkpoints'/(source['id']+'.pt')
    if digest(checkpoint)!=source['hashes']['best.pt']:
        raise ValueError('Unexpected checkpoint')
    # The target window affects only the rotary table and side-channel thresholds.
    plan = entry['plan']
    model = System(plan)
    params = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if entry['relation']=='ablation':
        params = {k:v for k,v in params.items() if not k.startswith('side.')}
    if 'derived' in entry:
        params['net.phase'] = model.net.phase
    model.load_state_dict(params)
    model.eval()
    model.harden(1.)
    if plan.get('scale') in ('swap','sparse'):
        from lab.refine import pack
    elif plan.get('scale'):
        from lab.scale import pack
    else:
        from night_model import pack
    blob = pack(model.net)
    raw = export(model.cfg,blob,(OLD/'v2048/decoder.bin').read_bytes(),spec['policy'],True)
    if raw!=(directory/'fixed.bin').read_bytes() or hashlib.sha256(blob).hexdigest()!=spec['model_sha256']:
        raise ValueError('Backbone differs')
    if model.side:
        side = fsm.pack(model.side) if plan['variant'] in fsm.VARIANTS else model.side.pack()
        if side!=(directory/'side.bin').read_bytes():
            raise ValueError('Side table differs')
    if budget(plan,model.cfg)!=spec['budget']:
        raise ValueError('Budget mismatch')
    return dict(name=key,parent=source['id'],checkpoint=digest(checkpoint),
                verified=True,rom_sha256=digest(directory/'fixed.bin'),side_sha256=spec['side_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    args=p.parse_args()
    print(restore(args.image))
