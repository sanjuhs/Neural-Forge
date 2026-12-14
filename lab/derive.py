"""Pre-test window sweeps and nested controls. No model training."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json
import struct

from night_data import digest
from night_model import Config, Student
from lab.replay import read, budget
from lab.study import save


def derive(root, parent, context=None, kv=None, remove=False):
    src = root/'archive'/parent
    if not (src/'complete').exists():
        raise ValueError('Missing parent')
    old = read(src/'plan.json')
    prev = Config(**old['config'])
    cfg = replace(prev,context=context or prev.context)
    plan = dict(old['plan'],context=cfg.context,kv=kv or old['plan'].get('kv',8))
    if remove:
        plan['variant'] = 'plain'
    hw = budget(plan,cfg)
    if not hw['memory_ok'] or not hw['cycles_ok']:
        raise ValueError('Over budget')
    name = parent+('bare' if remove else '')+'k'+str(plan['kv'])+'w'+str(cfg.context)
    dest = root/'archive'/name
    data = (src/'model.bin').read_bytes()
    if len(data)!=prev.budget(0)['rom_bytes']:
        raise ValueError('Incorrect image')
    update = dict(operation='ablation' if remove else 'cache',parent=parent,
                  trained_context=prev.context,source_sha256=digest(Path('lab/derive.py')))
    if prev.context!=cfg.context:
        phase = Student(cfg).phase.contiguous().numpy().astype('<f2').tobytes()
        data = data[:-prev.budget(0)['rotary_bytes']]+phase
    side = None
    if not remove and (src/'side.bin').is_file():
        side = bytearray((src/'side.bin').read_bytes())
        if side[:4] in (b'FST1',b'MEM1',b'ROL1',b'GAT1'):
            if struct.unpack_from('<H',side,10)[0]!=prev.context:
                raise ValueError('Context out of sync')
            struct.pack_into('<H',side,10,cfg.context)
        elif len(side)!=4096 and side[:4]!=b'NFS1':
            raise ValueError('Unsupported side branch')
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir()
    save(dest/'plan.json',dict(plan=plan,config=asdict(cfg),derived=update))
    (dest/'model.bin').write_bytes(data)
    if side:
        (dest/'side.bin').write_bytes(side)
    save(dest/'complete',{p.name:digest(p) for p in sorted(dest.iterdir())})
    return name


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('parent')
    p.add_argument('--without-side',action='store_true')
    p.add_argument('--kv',type=int,choices=(4,6,8))
    p.add_argument('--context',type=int,nargs='+',default=[None])
    a=p.parse_args()
    for length in a.context:
        print(derive(a.root,a.parent,length,a.kv,a.without_side))
