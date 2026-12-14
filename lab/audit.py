"""Offline audit of the release, including provenance, paired inferences and accounting."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from lab.layout import verify
from lab.restore import restore
from lab.study import OUT, check, read
from night_data import digest
from night_effect import paired


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root):
    selected = check(root)
    splits = read(root/'manifest.json')['splits']
    ledger = {v['id']:v for v in map(json.loads,(root/'ledger.jsonl').read_text().splitlines())}
    trained = {k:v for k,v in ledger.items() if v['relation']=='train'}
    curves = defaultdict(list)
    for point in map(json.loads,(root/'curves.jsonl').read_text().splitlines()):
        curves[point.pop('id')].append(point)
    require(curves.keys()==trained.keys(),'Missing curves')
    for key, trial in trained.items():
        points = curves[key]
        require(all(x['step']<y['step'] for x,y in zip(points,points[1:])),key+' step order')
        require(all(points[-1][k]==trial[field] for k,field in
                    [('step','steps'),('targets','targets'),('draws','draws')]),key+' totals')
        best = trial['best']
        require(best['bpc']==min(q.get(k,math.inf) for q in points for k in ('raw','avg'))
                and any(q['step']==best['step'] and q.get(best['source'])==best['bpc'] for q in points),
                key+' checkpoint')
    bill = read(root/'runpod.json')
    paid = [x for q in bill['per_queue'].values() for x in q['trials']]
    require(len(trained)==len(paid)==bill['training_runs'] and set(paid)==trained.keys(),'Run count')
    require(bill['campaign_pods_remaining']==0 and bill['terminated']==len(bill['per_queue'])
            and 0<bill['incremental_balance_change_usd']<=bill['cap_usd']==20,'Billing receipt')
    for label,name in selected.items():
        d = root/label
        require(restore(d)==read(d/'restore.json'),name+' weights')
        require(verify(d)==read(d/'layout.json'),name+' banks')
        require(read(d/'integer.json')==ledger[name]['integer'],name+' development selection')
        fixed = (d/'fixed.bin').read_bytes()
        side = (d/'side.bin').read_bytes() if (d/'side.bin').exists() else b''
        if side:
            rtl = read(d/'rtl.json')
            codec = read(d/'codec.json')
            banks = read(d/'placement.json')
            require(rtl['deployment_sha256']==digest(d/'deployment.json')
                    and rtl['max_issue_interval']<=rtl['allowance']
                    and rtl['runs'][name]['side_sha256']==digest(d/'side.bin'),name+' RTL')
            require(banks['fixed_sha256']==digest(d/'fixed.bin') and banks['side_sha256']==digest(d/'side.bin')
                    and min(banks['sram_free'],banks['free_after_reservation'])>=0,name+' allocation')
            require(codec['roundtrip'] and codec['fixed_sha256']==digest(d/'fixed.bin')
                    and codec['fsm_sha256']==digest(d/'side.bin')
                    and codec['split_sha256']==splits['dev']['sha256']
                    and abs(codec['ideal_bpc']-ledger[name]['integer']['bpc'])<1.e-10
                    and codec['archive_bytes']==codec['payload_bytes']+codec['frame_bytes'],name+' coder')
        for split in ('test','confirm'):
            stats = read(d/(split+'.json'))
            require(stats['fixed_sha256']==hashlib.sha256(fixed+side).hexdigest()
                    and stats['split_sha256']==splits[split]['sha256'],name+' evaluation identity')
            require(all(stats[f]==splits[split][f] for f in ('stories','targets','chars','bytes','range_nonempty')),
                    name+' split size')
            require(all(stats[f]==sum(x[f] for x in stats['per_story']) for f in ('targets','chars','bytes')),
                    name+' per-story totals')
            bpc = math.fsum(x['selected_nats'] for x in stats['per_story'])/math.log(2)/stats['chars']
            require(abs(bpc-stats['bpc'])<1.e-7 and stats['bpc']==stats['bits']/stats['chars'],name+' corpus BPC')
            if label!='control':
                actual=paired(read(root/'control'/(split+'.json')),stats)
                expected=read(root/(split+'_effects.json'))[label]
                require(actual['before_sha256']==expected['before_sha256']
                        and actual['after_sha256']==expected['after_sha256']
                        and actual['stories_improved']==expected['stories_improved']
                        and abs(actual['delta_bpc']-expected['delta_bpc'])<1.e-11
                        and max(abs(x-y) for x,y in zip(actual['delta_ci95'],expected['delta_ci95']))<1.e-11,
                        name+' paired comparison')
    print('Verified',len(ledger),'records,',len(trained),'training curves,',len(selected),'images and both splits.')


if __name__=='__main__':
    audit(OUT)
