"""Produce common story streams, optionally run all statistical experts."""
from pathlib import Path
import struct, subprocess, json, argparse
from lab.data import rows

def tokens(records):
    return b''.join(struct.pack('<I'+'H'*len(r['ids']),len(r['ids']),*r['ids']) for r in records)

def run(split, data, out, exe, decoder, phrase):
    out.mkdir(exist_ok=True,parents=True)
    records=rows(data,split)
    path=out/'tokens.bin'
    path.write_bytes(tokens(records))
    if not exe:return
    command=[exe,path,decoder,data/'prior.bin',phrase,out]
    report=subprocess.check_output(command,text=True)
    info={}
    for line in report.splitlines():
        name,n,rom,ram,clocks,assumptions=line.split('\t')
        if int(n)!=sum(len(r['ids'])-1 for r in records):raise ValueError('target mismatch')
        info[name]=dict(rom_bytes=int(rom),sram_bytes=int(ram),cycles=int(clocks),assumptions=assumptions)
    (out/'cost.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split')
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--exe',type=Path)
    p.add_argument('--decoder',type=Path,default=Path('results/overnight/v2048/decoder.bin'))
    p.add_argument('--phrase',type=Path)
    run(**vars(p.parse_args()))
