"""Freeze a quality choice and a smaller-area alternative using development records only."""
import argparse
import json
from pathlib import Path
from night_model import Config

# Fixed before opening either final evaluation split.
ALLOWANCE = 0.005
ENGINE_OUTLINE_MM2 = 0.4 * 0.4


def make_choice(record):
    fixed = record.get('fixed')
    if not fixed:
        return
    if fixed['split']!='dev' or not fixed['parity']['passed'] or not fixed['parity']['dev']['passed']:
        raise ValueError('Only verified development replays may enter selection')
    c = Config(**fixed['config'])
    hw = fixed['decision']['cost']
    if c.kv_dim != 16 or c.heads%4 or not hw['memory_ok'] or fixed['diagnostics']['zero_mass_targets_floored']:
        return
    # Sensitivity case from rtl/helpers/margin.py. Device integration is still open.
    slabs = sum((rows+31)//32 for _,rows,_,_ in c.matrices())
    tiles = c.heads//4*c.depth
    penalty = 9*slabs+tiles*(1+c.context)
    for plan in hw['schedules']:
        ticks = plan['scheduled_cycles']
        if not plan['target_met'] or ticks+penalty>hw['cycle_limit']:
            continue
        return dict(id=record['id'],dev_bpc=fixed['scores']['selected']['bpc'],
                    rom_banks=hw['rom_banks'],sram_banks=hw['sram_banks'],
                    rom_bytes=hw['rom_bytes'],sram_bytes=hw['sram_bytes'],
                    engines=plan['engines'],scheduled_cycles=ticks,
                    stress_cycles=ticks+penalty,outline_proxy_mm2=round(
                       hw['macro_mm2']+plan['engines']*ENGINE_OUTLINE_MM2,9),
                    fixed_sha256=fixed['fixed_sha256'],image_sha256=fixed['image_sha256'],
                    selection_sha256=fixed['selection_sha256'],decoder_sha256=fixed['decoder_sha256'],
                    executable_sha256=fixed['execution']['executable_sha256'],
                    clips=sum(fixed['diagnostics']['clipped'].values()))


def choose(records):
    rows = [valid for r in records if (valid:=make_choice(r))]
    if not rows:
        raise ValueError('No eligible candidates')
    best = min(rows,key=lambda r:(r['dev_bpc'],r['outline_proxy_mm2'],r['id']))
    low = min((r for r in rows if r['dev_bpc'] <= best['dev_bpc']+ALLOWANCE),
              key=lambda r:(r['outline_proxy_mm2'],r['dev_bpc'],r['stress_cycles'],r['id']))
    return dict(eligible=len(rows),primary=best,economy=low if low!=best else None,
                max_dev_gap=ALLOWANCE,engine_outline_mm2=round(ENGINE_OUTLINE_MM2,4),
                policy='Rank by integer development BPC. Within the gap, minimize macro plus engine outlines. No reranking on test data.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ledger',type=Path)
    args=p.parse_args()
    rows=[json.loads(line) for line in args.ledger.read_text().splitlines()]
    print(json.dumps(choose(rows),indent=2))
