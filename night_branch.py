"""Expand a matched cohort into new designs that pass both deployment screens."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
import json
import re

from fixed.cost import schedule
from night_model import Config
from night_search import cost


def shape(c):
    return (c.width,c.depth,c.heads,c.ff,c.vocab,c.context,c.bits,
            c.attention_bits or c.bits,c.down_bits or c.bits,c.embed_bits)


def neighbors(base, decoder, seen, limit=3):
    """Move one main axis, then refit the cache and FF width to both budgets."""
    changes = [
        ('wide',dict(width=base.width+32)),('narrow',dict(width=base.width-32)),
        ('heads',dict(heads=base.heads+4)),('deep',dict(depth=base.depth+1)),
        ('shallow',dict(depth=base.depth-1)),('few_heads',dict(heads=base.heads-4)),
        ('feedforward',dict(bits=6-base.bits,down_bits=6-base.bits)),
        ('down',dict(down_bits=6-(base.down_bits or base.bits)))]
    found = {}
    for axis,change in changes:
        seed = replace(base,attention_bits=base.attention_bits or base.bits)
        seed = replace(seed,**change)
        if not (160<=seed.width<=320 and 4<=seed.depth<=8 and 8<=seed.heads<=16):
            continue
        sram = 32768 - 512 - 2*(seed.width+seed.vocab)
        longest = min(176,sram//(36*seed.depth))
        if longest < 88:
            continue
        cap = min(4*seed.width if seed.bits==4 else 6*seed.width,1280)
        duplicate = False
        for ff in range(cap,seed.width+63,-32):
            # The SRAM buffer may be dominated by the FFN at small vocabularies.
            draft = replace(seed,context=longest//8*8,ff=ff)
            if draft.budget(decoder)['rom_bytes']>72*16384:
                continue
            for window in range(draft.context, max(79,draft.context-32), -8):
                cfg = replace(draft,context=window)
                legal = cost(cfg,decoder)
                if not legal:
                    continue
                integer = schedule(cfg,decoder)
                if not integer['minimum_passing_engines']:
                    continue
                ticks = integer['schedules'][-1]['scheduled_cycles']
                if ticks>390000:
                    continue
                if shape(cfg) in seen:
                    duplicate = True
                    break
                found[axis] = dict(config=asdict(cfg),engines=integer['minimum_passing_engines'],
                    rom_banks=integer['rom_banks'],sram_banks=integer['sram_banks'],cycles_four=ticks)
                break
            if duplicate or axis in found:
                break
    # Explore both capacity and precision. Preserve distinct types of changes.
    order = (('wide','narrow'), ('feedforward','down'), ('deep','heads','shallow','few_heads'))
    selected = []
    for group in order:
        for axis in group:
            if duplicate or axis in found:
                selected.append(axis)
                break
    selected += [axis for axis in found if axis not in selected]
    return {key:found[key] for key in selected[:limit]}


def branch(ledger, cohort, new, count=3, steps=55000, exclude=()):
    if not all(re.fullmatch('[A-Z][0-9]',v) for v in (cohort,new)) or cohort==new:
        raise ValueError('Different two-character cohort IDs required')
    pool = {}
    seen = {shape(Config(**v)) for v in exclude}
    for row in ledger:
        if row['family'] != 'mqa' or row['relation'] != 'train':
            continue
        plan = row['plan']
        model = Config(**plan['config'])
        if row['id'].startswith(new):
            continue
        if re.fullmatch(cohort+'[0-9]',row['id']):
            seen.add(shape(model))
            if row.get('screen') and model.embed_bits==4 and model.kv_dim==16:
                pool[row['id']] = row
    fields = ('data_hash','steps','seed','stories','lr','batch_tokens')
    if len(pool)<2 or len({tuple(r['plan'].get(k) for k in fields) for r in pool.values()})!=1:
        raise ValueError('Need matched training seeds, steps, sampling and data')
    leader = min(pool.values(),key=lambda row:(row['screen']['bpc'],row['id']))
    decoder = leader['paged']['decoder_bytes']
    winner = Config(**leader['plan']['config'])
    choices = neighbors(winner,decoder,seen,count)
    if len(choices)<count:
        raise ValueError('Not enough eligible designs')
    return {'name':new+'branch','cohort':{k:r['screen']['bpc'] for k,r in pool.items()},
            'parent':leader['id'],'mutations':choices,
            'configs':{new+str(i):r['config'] for i,r in enumerate(choices.values())},
            'screen':['--steps','10000','--every','1000','--seed','47','--lr','0.002','--stories'],
            'restart':True,'promote':1,
            'continue':['--steps',str(steps),'--every','2500','--seed','91','--lr','0.0018',
                        '--stories','--burn','0.26','--ramp','0.40','--average','750']}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    p.add_argument('cohort')
    p.add_argument('new')
    p.add_argument('--steps',type=int,default=55000)
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--exclude-spec', type=Path)
    a=p.parse_args()
    if not 1<=a.count<=9 or a.steps<=0:
        p.error('Positive steps and one to nine designs required')
    rows=[json.loads(line) for line in a.ledger.read_text().splitlines()]
    avoid = json.loads(a.exclude_spec.read_text())['configs'].values() if a.exclude_spec else ()
    print(json.dumps(branch(rows,a.cohort,a.new,a.count,a.steps,avoid),indent=2))
