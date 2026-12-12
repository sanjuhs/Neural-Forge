"""Compare a frozen model with and without cache anchoring and suffix copy on dev."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import night_adapt as adapt
from budget import screen
from night_cost import estimate
from night_data import docs
from night_eval import evaluate, page_table
from night_model import Config, unpack


def selection(path, data, device, mode="anchor"):
    cfg = Config(**json.loads((path/'plan.json').read_text())['config'])
    image = (path/'model.bin').read_bytes()
    net = unpack(cfg, image).to(device)
    net.anchor = mode == "anchor"
    net.paged = True
    rows = docs(data, 'dev')
    cal = adapt.calibration_docs(data)
    # Q8.8 inverse temperature is folded into the host sampler.
    grid = [256/k for k in range(232, 281, 4)]
    result = evaluate(net, cal, 16, temperatures=grid)
    temp = min(result['calibration'], key=lambda t: t['bpc'])['temperature']
    policy = adapt.fit(net, cal, temperature=temp, batch_size=16)
    paired = adapt.evaluate(net, rows, policy, batch_size=16)
    plain = evaluate(net, rows, 16)['bpc']
    pages = page_table(cfg).nbytes
    decoder = (data/'decoder.bin').stat().st_size
    limits = estimate(cfg, decoder + pages + 4)
    costs = adapt.hardware()
    variants = []
    for copy in (False, True):
        rom = limits['rom_bytes'] + (costs['extra_rom_bytes'] if copy else 0)
        ram = limits['sram_bytes'] + (costs['extra_sram_bytes'] if copy else 0)
        # Allow serial page-table reads at bank cooldown and phase composition.
        extra = (cfg.kv_dim//2)*10 + cfg.kv_dim*4 + 16
        extra += costs['extra_cycles_worst'] if copy else 0
        for item in limits['schedules']:
            ticks = item['scheduled_cycles'] + extra
            cost = screen(rom, ram, ticks)
            if cost['memory_ok'] and cost['cycles_ok']:
                variants.append(dict(copy=copy, engines=item['engines'], **cost,
                                     bpc=paired['bpc' if copy else 'base_bpc'],
                                     bpb=paired['bpb' if copy else 'base_bpb']))
                break
    if not variants:
        raise ValueError('no scheduled variant meets budgets')
    best = min(variants, key=lambda v: v['bpc'])
    report = dict(image_sha256=hashlib.sha256(image).hexdigest(),
                  calibration_bpc=min(r['bpc'] for r in result['calibration']),
                  mode=mode, plain_bpc=plain, policy=policy, page_bytes=pages, decoder_bytes=decoder,
                  candidates=variants, selected=best)
    (path/('selection.json' if net.anchor else 'paged.json')).write_text(json.dumps(report, indent=2)+'\n')
    print(path.name, mode, round(plain,6), 'calibrated', round(paired['base_bpc'],6),
          'selected', best['copy'], round(best['bpc'],6), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trials', nargs='+', type=Path)
    p.add_argument('--data', default=Path('data'), type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--mode', choices=['anchor','paged'], default='anchor')
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    for path in a.trials:
        selection(path, a.data, a.device, a.mode)
