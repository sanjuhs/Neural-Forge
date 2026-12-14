"""Dev-only intervention on learned writes. No retraining and no new candidates."""
import argparse
import tempfile
from pathlib import Path
from collections import Counter

from lab.replay import read, evaluate
from lab.study import save
from night_data import digest


def intervene(src, data, exe):
    rom, side = src/'fixed.bin', src/'side.bin'
    spec = read(src/'deployment.json')
    original = side.read_bytes()
    if digest(side)!=spec['side_sha256'] or original[:4]!=b'MEM1' or len(original)!=7184:
        raise ValueError('Expected a verified MEM1 model')
    keyed = spec['variant']=='keycount'
    act = original[4112:6160]
    offset = 0x11 if keyed else 0x55
    slopes = bytearray(original)
    slopes[6161::2]=bytes(512)
    constant = original[:4112]+bytes([offset])*2048+original[6160:]
    # Preserves the exact histogram of commands and changes the input binding.
    shifted = original[:4112]+act[1:]+act[:1]+original[6160:]
    assignments = dict(Counter(act)) if keyed else dict(Counter((x>>j)&3 for x in act for j in range(0,8,2)))
    reports={}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'fixed.bin').write_bytes(rom.read_bytes())
        for name,blob in [('one_per_occurrence',constant),('disable_count',slopes),('permuted',shifted)]:
            (folder/'side.bin').write_bytes(blob)
            save(folder/'deployment.json',dict(spec,side_sha256=digest(folder/'side.bin')))
            reports[name]=evaluate(folder,data,'dev',exe,folder/'out.bin')
    ref=read(src/'integer.json')
    return dict(id=spec['name'],variant=spec['variant'],assignments=assignments,
                original=ref,interventions=reports,delta_bpc={k:r['bpc']-ref['bpc'] for k,r in reports.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('name')
    p.add_argument('out',type=Path)
    a=p.parse_args()
    src=a.root/'fixed'/a.name
    kv=read(src/'deployment.json')['kv']
    result=intervene(src,a.root/'data',a.root/'bin'/('probe'+str(kv)))
    save(a.out,result)
    print(result['delta_bpc'])
