"""Budget and run an integer trial. The readout policy is fixed to D82."""
import argparse
from pathlib import Path
import json, math, subprocess, tempfile
import numpy as np

from budget import screen
from night_model import Config
from night_data import digest
from lab import delta, fsm, faststate, kv_cost
from lab.data import rows
from lab.streams import tokens
from fixed.study import export
from fixed.cost import schedule

OLD=Path('results/overnight')
def read(path):
    return json.loads(path.read_text())


def budget(plan,cfg):
    v=plan['variant']
    if v in delta.VARIANTS:
        c=delta.cost(cfg,v)
        return dict(**screen(c['rom_bytes'],c['sram_bytes'],c['cycles']),engines=4,detail=c)
    if v in fsm.VARIANTS:
        extra=fsm.cost(cfg,v)
    elif v in ('slow128','mixed128','slow8','slowpair8'):
        from lab import slow
        extra=slow.cost(cfg,v)
    elif v in ('margin','clearance'):
        from lab import gate
        extra=gate.cost(cfg,v)
    elif v in faststate.VARIANTS:
        extra=faststate.cost(cfg,v)
    elif v in ('cast','dialog'):
        from lab import role_net
        extra=role_net.cost(cfg,v)
    elif v in ('keycount','writecount'):
        from lab import memory
        extra=memory.cost(cfg,v)
    elif v=='counts':
        extra=dict(rom_bytes=4096,sram_bytes=2048,cycles=16896,
                   assumptions='Saturating byte histogram. Pipelined x32 paired rows at ten clocks, three extra clocks per ID and control.')
    elif v=='plain':
        extra=dict(rom_bytes=0,sram_bytes=0,cycles=0,assumptions='No additional predictor')
    else:
        raise ValueError(v)
    if plan.get('solo'):
        # Extra space for sampling, normalization, token decoder and one int16 logit vector.
        return dict(**screen(extra['rom_bytes']+12489+512,extra['sram_bytes']+4608,extra['cycles']+40000),
                    engines=1,detail=extra)
    kv=plan.get('kv',8)
    base=schedule(cfg,12489,True) if kv==8 else kv_cost.schedule(cfg,12489,True,kv_bits=kv)
    slabs=sum((r+31)//32 for _,r,_,_ in cfg.matrices())
    stalls=9*slabs+cfg.heads//4*cfg.depth*(1+cfg.context)
    for s in base['schedules']:
        cycles=s['scheduled_cycles']+stalls+extra['cycles']
        hw=screen(base['rom_bytes']+extra['rom_bytes'],base['sram_bytes']+extra['sram_bytes'],cycles)
        if hw['cycles_ok']: break
    return dict(**hw,engines=s['engines'],base_cycles=s['scheduled_cycles'],stall_cycles=stalls,detail=extra)


def prepare(trial, dest):
    spec=read(trial/'plan.json')
    c=Config(**spec['config'])
    plan=spec['plan']
    hw=budget(plan,c)
    if not hw['memory_ok'] or not hw['cycles_ok'] or plan.get('solo') or plan['variant'] in delta.VARIANTS:
        raise ValueError(f'No eligible fixed backbone for {trial}')
    policy=read(OLD/'primary/paged.json')['policy']
    raw=(trial/'model.bin').read_bytes()
    rom=export(c,raw,(OLD/'v2048/decoder.bin').read_bytes(),policy,True)
    side=(trial/'side.bin').read_bytes() if (trial/'side.bin').exists() else b''
    if len(rom)!=hw['rom_bytes']-hw['detail']['rom_bytes'] or len(side)!=hw['detail']['rom_bytes']:
        raise ValueError('Storage accounting mismatch')
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'fixed.bin').write_bytes(rom)
    if side:(dest/'side.bin').write_bytes(side)
    info=dict(name=trial.name,variant=plan['variant'],kv=plan.get('kv',8),config=spec['config'],
              budget=hw,model_sha256=digest(trial/'model.bin'),rom_sha256=digest(dest/'fixed.bin'),
              side_sha256=digest(dest/'side.bin') if side else None,policy=policy)
    (dest/'deployment.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def evaluate(dest,data,split,exe,out):
    spec=read(dest/'deployment.json')
    side=spec['side_sha256']
    if digest(dest/'fixed.bin')!=spec['rom_sha256'] or (side and digest(dest/'side.bin')!=side):
        raise ValueError('Image changed')
    records=rows(data,split)
    with tempfile.TemporaryDirectory() as root:
        src=Path(root)/'input'
        src.write_bytes(tokens(records))
        args=[exe,dest/'fixed.bin',src,out]
        if side:args.append(dest/'side.bin')
        line=subprocess.check_output(args,text=True).split()
    count,bits=int(line[0]),float(line[1])
    obs=np.fromfile(out,'<f4').reshape(-1,2)
    if (len(line)!=11 or count!=len(obs) or count!=sum(len(r['ids'])-1 for r in records)
        or not np.all(np.isfinite(obs)) or not np.all(obs[:,0]<=obs[:,1]) or obs.max()>0
        or abs(-obs[:,0].sum(dtype=np.float64)/math.log(2)-bits)>1.e-6*bits):
        raise ValueError('Invalid trace')
    chars=sum(r['chars'] for r in records)
    size=sum(r['bytes'] for r in records)
    return dict(split=split,stories=len(records),targets=count,chars=chars,bytes=size,
                bits=bits,bpc=bits/chars,bpb=bits/size,backbone_diagnostics=list(map(int,line[2:])),
                rom_sha256=spec['rom_sha256'],side_sha256=side,exe_sha256=digest(exe),
                split_sha256=digest(data/(split+'.jsonl')),trace_sha256=digest(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--exe',type=Path,required=True)
    a=p.parse_args()
    prepare(a.trial,a.dest)
    report=evaluate(a.dest,a.data,'dev',a.exe,a.dest/'integer.bin')
    (a.dest/'integer.json').write_text(json.dumps(report,indent=2)+'\n')
    print(a.trial.name,report['bpc'])
