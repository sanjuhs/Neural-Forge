"""Build an auditable ledger from trial artifacts without opening evaluation corpora."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from night_search import summary


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def ema(trial):
    stats = read(trial/'dev.json')
    costs = read(trial/'ema_cost.json')
    options = []
    for key,field in [('raw','bpc'),('calibrated','calibrated_bpc'),('copy','copy_bpc')]:
        plan = costs[key]
        for timing in plan['schedules']:
            if timing['target_met'] and plan['memory_ok']:
                options.append(dict(id=trial.name,bpc=stats[field],bpb=stats[field]*stats['chars']/stats['bytes'],
                                    copy=key=='copy',ema_variant=key,engines=timing['engines'],
                                    cycles=timing['scheduled_cycles'],
                                    **{k:plan[k] for k in ('rom_banks','sram_banks','macro_mm2','rom_bytes','sram_bytes')}))
                break
    return min(options,key=lambda r:r['bpc'],default=None)


def row(trial, fixed_dir):
    plan = read(trial/'plan.json')
    if not plan:
        return
    name = trial.name
    resize = 'resize_parent' in plan
    if resize and plan.get("trained_context") == plan["config"]["context"]:
        return  # Rebuilding the same context duplicates the parent image.
    if not resize and not (trial/'done.json').is_file():
        return
    family = plan.get('family','mqa')
    packed = read(trial/'paged.json')
    stats = read(trial/'dev.json')
    if family == 'mqa' and not packed:
        return
    if family == 'ema' and not (trial/'ema_cost.json').is_file():
        return
    relation = 'resize' if resize else 'average' if plan.get('average_parent') else 'train'
    record = dict(id=name, family=family, relation=relation, plan=plan)
    if not resize:
        record['checkpoint'] = read(trial/'best.json')
    if relation == 'train':
        curve = [json.loads(line) for line in (trial/'curve.jsonl').read_text().splitlines()]
        if curve[-1]['step'] != plan['steps']:
            raise ValueError(f'Partial training trace for {name}')
        record['curve'] = curve
    if family == 'teacher':
        record['reference'] = read(trial/'reference.json')
        return record
    if packed:
        record['paged'] = packed
        result = summary(trial,packed['decoder_bytes'])
    else:
        result = ema(trial)
        record['ema'] = {k:v for k,v in stats.items() if k not in ('story_nats','copy_story_nats')}
    digest = (packed or stats)['image_sha256']
    if (not resize or (trial/'model.bin').exists()) and hashlib.sha256((trial/'model.bin').read_bytes()).hexdigest() != digest:
        raise ValueError(f'Packed image mismatch for {name}')
    record.update(screen=result, image_sha256=digest)
    if fixed_dir:
        proof = read(fixed_dir/(name+'.json'))
        if proof:
            if (proof['image_sha256'] != digest or proof['split'] != 'dev'
                or proof['selection_sha256'] != hashlib.sha256((trial/'paged.json').read_bytes()).hexdigest()
                or not proof['parity']['passed']):
                raise ValueError(f'Unmatched integer evidence for {name}')
            record['fixed'] = {k:v for k,v in proof.items() if k!='per_story'}
    return record


def ranking(records):
    for r in records:
        if not r.get('screen'):
            continue
        plan = r['plan']
        config = plan['config']
        fixed = r.get('fixed')
        cost = fixed['decision']['cost'] if fixed else {}
        hardware = next((x for x in cost.get('schedules',[]) if x['target_met']),{})
        yield dict(id=r['id'],family=r['family'],relation=r['relation'],
                   parent=plan.get('resize_parent') or plan.get('average_parent') or
                      (Path(plan['parent']).parent.name if plan.get('parent') else ''),
                   seed=plan['seed'],updates=plan['steps'] if r['relation']=='train' else 0,
                   shape=f"{config['depth']}x{config['width']}",ff=config['ff'],heads=config['heads'],
                   kv_dim=config['kv_dim'],context=config['context'],vocab=config['vocab'],
                   up_bits=config['bits'],attention_bits=config.get('attention_bits') or config['bits'],
                   down_bits=config.get('down_bits') or config['bits'],embedding_bits=config['embed_bits'],
                   dev_bpc=round(r['screen']['bpc'],8),dev_bpb=round(r['screen']['bpb'],8),
                   rom_banks=r['screen']['rom_banks'],sram_banks=r['screen']['sram_banks'],
                   engines=r['screen']['engines'],cycles=r['screen']['cycles'],
                   fixed_bpc=round(fixed['scores']['selected']['bpc'],8) if fixed else None,
                   fixed_rom=cost.get('rom_bytes'),fixed_sram=cost.get('sram_bytes'),
                   fixed_engines=hardware.get('engines'),fixed_cycles=hardware.get('scheduled_cycles'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--fixed',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    records = [v for t in sorted(a.root.iterdir()) if t.is_dir() and (v:=row(t,a.fixed))]
    scores = sorted(ranking(records),key=lambda r:r['dev_bpc'])
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'ledger.jsonl').open('w') as f:
        for record in records:
            print(json.dumps(record,separators=(',',':'),allow_nan=False),file=f)
    with (a.out/'dev.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=scores[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(scores)
    curves = [r['curve'][-1] for r in records if 'curve' in r]
    print('trained',len(curves),'scored designs',len(scores),'fixed',sum('fixed' in r for r in records),
          'updates',sum(r['step'] for r in curves),'draws',sum(r['tokens'] for r in curves),
          'scored targets',sum(r.get('scored_targets',r['tokens']) for r in curves))


if __name__ == '__main__':
    main()
