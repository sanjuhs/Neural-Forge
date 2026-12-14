"""Pin a fresh V2-GPT4 benchmark. Nonempty story offsets, never arbitrary token cuts."""
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import night_data as nd

RANGES = dict(dev=(6200,6392), fit=(6600,7112), tune=(7200,7456),
              test=(16000,18000), confirm=(18000,19000))

def prepare(source, out):
    out.mkdir(exist_ok=True, parents=True)
    meta=json.loads((source/'metadata.json').read_text())
    for name in ('train.bin','tokenizer.json','decoder.bin'):
        if nd.digest(source/name)!=meta['sha256'][name]:
            raise ValueError(name)
    if nd.digest(source/'valid.txt')!=nd.HASH['valid']:
        raise ValueError('validation checksum')
    valid=[s for s in nd.records(source/'valid.txt') if s]
    if len(valid)!=len(set(valid)):
        raise ValueError('duplicate evaluation text')
    tok=Tokenizer.from_file(str(source/'tokenizer.json'))
    pieces=nd.table(tok)
    used=set(range(6500,6596))|set(range(10000,16000))
    manifest={'revision':nd.REV,'tokenizer':meta['sha256']['tokenizer.json'],
              'prior_source':meta['sha256']['train.bin'],'splits':{}}
    for k,(a,b) in RANGES.items():
        ids=set(range(a,b))
        if ids & used or b>len(valid):
            raise ValueError('overlap')
        used |= ids
        stats=nd.write_split(out,k,valid[a:b],tok,pieces)
        path=out/(k+'.jsonl')
        manifest['splits'][k]=dict(stats,sha256=nd.digest(path),range_nonempty=[a,b])
        if k=='dev' and nd.digest(path)!=meta['sha256']['dev.jsonl']:
            raise ValueError('development changed')
    freq=np.bincount(np.memmap(source/'train.bin',dtype='<u2',mode='r'),minlength=2048)
    freq[0]=0
    np.rint(freq*65535/freq.max()).clip(1,65535).astype('<u2').tofile(out/'prior.bin')
    manifest['prior_sha256']=nd.digest(out/'prior.bin')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def rows(data,split):
    if split not in RANGES:
        raise ValueError(split)
    spec=json.loads((data/'manifest.json').read_text())['splits'][split]
    path=data/(split+'.jsonl')
    if nd.digest(path)!=spec['sha256'] or list(RANGES[split])!=spec['range_nonempty']:
        raise ValueError(split)
    return list(map(json.loads,path.read_text().splitlines()))

if __name__=='__main__':
    import sys
    prepare(*map(Path,sys.argv[1:]))
