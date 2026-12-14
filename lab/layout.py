"""Round-trip the whole selected image, side table included, through x32 ROM banks."""
import argparse
from pathlib import Path
from dataclasses import asdict

from budget import ROM_BANK_BYTES, SRAM_BANK_BYTES
from fixed.banks import parse, recover, reconstruct
from night_rom import interleave, stripe, check_reads, digest as sha
from lab.replay import read, budget
from lab.study import save


def verify(folder, export=None):
    spec = read(folder/'deployment.json')
    rom = (folder/'fixed.bin').read_bytes()
    side = (folder/'side.bin').read_bytes() if spec['side_sha256'] else b''
    if sha(rom)!=spec['rom_sha256'] or (side and sha(side)!=spec['side_sha256']):
        raise ValueError('Unexpected ROM')
    cfg, assets, copy = parse(rom)
    if not copy or asdict(cfg)!=spec['config']:
        raise ValueError('Changed descriptor')
    cost = budget(dict(kv=spec['kv'],variant=spec['variant']),cfg)
    if cost!=spec['budget'] or not cost['memory_ok'] or not cost['cycles_ok']:
        raise ValueError('Budget failure')
    prefix, _ = interleave(cfg,assets)
    pad = (-len(prefix))%4
    offset = len(prefix)+pad
    payload = bytes(prefix)+bytes(pad)+side
    capacity = cost['rom_banks']*ROM_BANK_BYTES
    if len(payload)>capacity or len(payload)!=cost['rom_bytes']+pad:
        raise ValueError('Cannot fit word alignment')
    banks = stripe(payload,cost['rom_banks'])
    doc = check_reads(cfg,payload,banks,cost['engines'])
    raw = recover(banks)
    if (reconstruct(raw[:len(prefix)],cfg.budget(0)['rom_bytes'])!=rom
        or raw[offset:offset+len(side)]!=side or any(raw[len(payload):])):
        raise ValueError('Failed ROM round trip')
    if export:
        export.mkdir(parents=True,exist_ok=False)
        for i,b in enumerate(banks):
            (export/f'bank_{i:02}.bin').write_bytes(b)
    weights = sum(r*c*b//32 for _,r,c,b in cfg.matrices())
    scale = sum(r//2 for _,r,c,b in cfg.matrices())
    if weights + scale != doc['matrix_words']:
        raise ValueError('Projection counts disagree')
    return dict(name=spec['name'],logical_bytes=cost['rom_bytes'],alignment_bytes=pad,
                unused_rom_bytes=capacity-len(payload),
                unused_sram_bytes=cost['sram_banks']*SRAM_BANK_BYTES-cost['sram_bytes'],
                descriptor_byte=cfg.budget(0)['rom_bytes'], side_byte=offset if side else None,
                side_bytes=len(side), stripe='word n to bank n mod B, row floor(n/B)',
                bank_sha256=[sha(b) for b in banks],matrix_replay=doc,weight_words=weights,
                scale_words=scale,full_cache_stress_clocks=cost['cycles'],
                modeled_tokens_per_second=40_000_000/cost['cycles'],
                scope='Checked payload readback and projection cooldown. Other reads and SRAM use are analytical. No routed timing or whole-chip power estimate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--export',type=Path)
    p.add_argument('--report',type=Path)
    a=p.parse_args()
    result=verify(a.image,a.export)
    save(a.report or a.image/'layout.json',result)
    print(result['name'],result['unused_rom_bytes'],result['unused_sram_bytes'])
