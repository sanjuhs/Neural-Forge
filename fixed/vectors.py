"""Capture every projection at the first cache overwrite for rtl/image_check.py.

Replay a single input position from the actual streaming decoder's KV writes.
Check the complete prefix against the independent causal integer reference.
All history comes from the first eligible development story.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
import torch

from night_data import SPLITS, digest
from .reference import clamp, parity, record_format, residual, shift
from .study import execute, load_split, prepare


def projections(cfg, rom, inputs, trace):
    """Recover Q10 stimuli and raw signed dot sums at the last input position."""
    w,h,d,t = cfg.width,cfg.heads,cfg.kv_dim,cfg.context
    pos = len(inputs)-1
    if pos < t or len(trace)!=len(inputs) or inputs[0]!=0 or min(inputs[1:])<=0:
        raise ValueError("Expected a complete cold-start trace through a cache wrap")
    header = struct.unpack_from("<16H",rom)
    root_w,adj = header[11],header[15]
    offset = 32
    raw = {}
    result = {}
    for name,r,c,bits in cfg.matrices():
        codes = np.frombuffer(rom,"u1",r*c*bits//8,offset).astype(np.int32)
        fields = ((codes[:,None] >> np.arange(0,8,bits)) & ((1<<bits)-1)).reshape(r,c)
        vals = fields*2-3 if bits==2 else fields-8
        offset += len(codes)
        scales = np.frombuffer(rom,"<u2",r,offset).astype(np.int64)
        raw[name] = vals,scales
        offset += 2*r
    norms = np.frombuffer(rom,"<u2",(2*cfg.depth+1)*w,offset).astype(np.int64).reshape(-1,w)
    offset += 2*norms.size
    phases = np.frombuffer(rom,"<i2",(t+32)*d,offset).astype(np.int64).reshape(-1,d//2,2)
    offset += 2*phases.size
    lut = np.frombuffer(rom,"<u2",128,offset).astype(np.int64)

    def project(name, x, out_bits=10):
        vals,scales = raw[name]
        if x.shape!=(vals.shape[1],) or x.min()<-32768 or x.max()>32767:
            raise ValueError(f"Invalid int16 inputs for {name}")
        dots = vals @ x
        if np.abs(dots).max()>=2**31:
            raise ValueError(f"Signed dot overflow for {name}")
        result[name] = dict(x=torch.from_numpy(x.astype(np.int16)),
                            dot=torch.from_numpy(dots.astype(np.int32)),fraction_bits=10)
        return shift(dots*scales,28-adj-out_bits)

    def norm(x, i):
        rms = math.isqrt((int(x @ x)<<16)//w + 42950)
        inv = ((1<<32)+rms//2)//rms
        return clamp(shift(shift(x*inv,12)*norms[i],16))

    c,s = phases[pos%t].T
    u,v = phases[t+(pos//t)%32].T
    cos,sin = shift(c*u-s*v,14),shift(c*v+s*u,14)
    token = inputs[-1]
    table,scales = raw["table"]
    x = residual(shift(table[token]*scales[token]*root_w,21-adj))
    for i in range(cfg.depth):
        prefix = f"blocks.{i}."
        z = clamp(project(prefix+"qkv",norm(x,2*i))).reshape(h+2,d)
        a,b = np.split(z[:-1],2,axis=1)
        z[:-1] = clamp(shift(np.concatenate([a*cos-b*sin,a*sin+b*cos],axis=1),14))
        # The reported K and V must agree with this independently replayed
        # projection before we trust its input as a stimulus.
        history = trace["kv"][-t:,i]
        peaks = np.maximum(np.abs(z[h:]).max(1,keepdims=True),1)
        codes = (z[h:]*127+peaks//2)//peaks
        np.testing.assert_array_equal(codes,history["codes"][-1])
        np.testing.assert_array_equal(peaks[:,0],history["peaks"][-1])

        k,v = history["codes"].astype(np.int64).transpose(1,0,2)
        pk,pv = history["peaks"].astype(np.int64).T
        scores = clamp(shift((z[:h] @ k.T)*pk*129,28))
        exp_index = shift((scores.max(1,keepdims=True)-scores)*47274,16)
        div = 1 << np.minimum(exp_index>>7,32)
        mass = (lut[exp_index&127]+div//2)//div
        den = 127*mass.sum(1,keepdims=True)
        y = clamp(((mass*pv) @ v + den//2)//den)
        x = residual(x+project(prefix+"out",y.reshape(-1),8))
        hidden = np.maximum(clamp(project(prefix+"up",norm(x,2*i+1))),0)
        x = residual(x+project(prefix+"down",hidden,8))
    logits = clamp(project("table",norm(x,2*cfg.depth),9))
    np.testing.assert_array_equal(logits,trace["logits"][-1])
    return {name:result[name] for name in raw}


def capture(trial, data, rom_path, exe, workdir, selection=None):
    choice = selection or trial/"paged.json"
    cfg,rom,sel,meta,_ = prepare(trial,data,choice,rom_path)
    docs = load_split(data,"dev",meta)
    pos = cfg.context
    index = next(i for i,row in enumerate(docs) if len(row["ids"])>=pos+2)
    # One label feeds the likelihood test. No label is visible to projections.
    ids = docs[index]["ids"][:pos+2]
    with tempfile.TemporaryDirectory(dir=workdir) as root:
        tmp = Path(root)
        diagnostics,output = execute(exe,tmp,rom,cfg.vocab,[dict(ids=ids)],trace=True)
        checked = parity(cfg,rom,ids,tmp/"trace.bin",output)
        history = np.fromfile(tmp/"trace.bin",dtype=record_format(cfg.depth,cfg.vocab))
        matrices = projections(cfg,rom,ids[:-1],history)
    info = dict(image_sha256=sel["image_sha256"], fixed_sha256=hashlib.sha256(rom).hexdigest(),
                executable_sha256=digest(exe), selection_sha256=digest(choice),
                dev_sha256=meta["sha256"]["dev.jsonl"], dev_index=index,
                nonempty_story_index=SPLITS["dev"][0]+index, input_position=pos,
                input_token=ids[pos], cache_slot=pos%cfg.context, anchor=False, paged=True,
                arithmetic="signed int16 Q10 projection input, unscaled signed int32 sum",
                prefix_parity=checked, diagnostics=diagnostics,
                matrices=len(matrices), rows=sum(a["dot"].numel() for a in matrices.values()))
    return dict(trace=info, matrices=matrices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--rom",type=Path,required=True)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--selection",type=Path,help="Defaults to TRIAL/paged.json")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new .pt output path")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    obj = capture(a.trial,a.data,a.rom,a.exe,a.out.parent,a.selection)
    with a.out.open("xb") as f:
        torch.save(obj,f)
    print(json.dumps(obj["trace"],indent=2))


if __name__ == "__main__":
    main()
