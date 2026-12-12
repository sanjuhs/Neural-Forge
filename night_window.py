"""Change inference context without retraining. Rebuild and charge the rotary table."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json

from night_model import Config, Student
from night_search import cost, summary
from night_select import selection


def resize(src, folder, width):
    plan = json.loads((src/'plan.json').read_text())
    old = Config(**plan['config'])
    cfg = replace(old, context=width)
    original = (src/'model.bin').read_bytes()
    pos = old.budget(0)
    if len(original) != pos['rom_bytes']:
        raise ValueError('Invalid packed length')
    # Keep every matrix, norm, scale and bias byte unchanged.
    phase = Student(cfg).phase.contiguous().numpy().tobytes()
    out = original[:-pos['rotary_bytes']] + phase
    if len(out) != cfg.budget(0)['rom_bytes']:
        raise ValueError('Mismatch in the new rotary table')
    folder.mkdir(parents=True,exist_ok=False)
    plan.update(config=asdict(cfg), trained_context=old.context, resize_parent=src.name,
                original_sha256=hashlib.sha256(original).hexdigest(), out=folder.name)
    for key in ('budget', 'memory'):
        plan.pop(key,None)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2))
    (folder/'model.bin').write_bytes(out)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--lengths',type=int,nargs='+',required=True)
    args = p.parse_args()
    size = (args.data/'decoder.bin').stat().st_size
    model = Config(**json.loads((args.trial/'plan.json').read_text())['config'])
    for length in args.lengths:
        if length == model.context or not cost(replace(model,context=length),size,False):
            continue
        dest = args.trial.with_name(args.trial.name + 'w' + str(length))
        resize(args.trial,dest,length)
        selection(dest,args.data,args.device,'paged')
        result = summary(dest,size)
        (dest/'window.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
