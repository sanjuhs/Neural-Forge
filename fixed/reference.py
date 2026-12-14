"""Independent dense causal integer reference for checking the streaming trace.

This is an offline oracle. Its full attention matrices and unpacked weights are
never part of deployment memory. All operations through output masses are integer.
"""
import math
import struct

import numpy as np

from night_adapt import signals


def shift(x, n):
    return (x + (1 << (n-1))) >> n


def clamp(x):
    return np.clip(x, -32768, 32767)


def residual(x):
    return np.clip(x,-131072,131071)


def dense(rom, ids, *, kv_bits=8):
    """Compute causal histories. Trace codes stay unpacked for each precision."""
    if kv_bits not in (4, 6, 8):
        raise ValueError("Expected 4, 6 or 8 bits per cache code")
    magnitude = (1 << (kv_bits-1)) - 1
    qbits = {4:12, 6:15, 8:14}[kv_bits]
    reciprocal = (1 << qbits) // magnitude
    _, w, h, ff, layers, span, emb, att, up, down, temp, root_w, copy, _, vocab, adj = struct.unpack_from("<16H",rom)
    cursor = 32
    inputs = np.asarray(ids[:-1],dtype=np.int64)
    targets = np.asarray(ids[1:],dtype=np.int64)
    n = len(inputs)

    def take(dtype, count):
        nonlocal cursor
        raw = np.frombuffer(rom, dtype=dtype, count=count, offset=cursor)
        cursor += raw.nbytes
        return raw.astype(np.int64)

    def matrix(r, c, b):
        coded = take("u1",r*c*b//8)
        scales = take("<u2",r)
        fields = (coded[:,None] >> np.arange(0,8,b)) & ((1<<b)-1)
        vals = fields*2-3 if b==2 else fields-8
        return vals.reshape(r,c).astype(np.int32), scales

    table = matrix(vocab,w,emb)
    blocks = [(matrix((h+2)*16,w,att), matrix(w,h*16,att), matrix(ff,w,up),
               matrix(w,ff,down)) for _ in range(layers)]
    weights = take("<u2",(2*layers+1)*w).reshape(-1,w)
    local = take("<i2",span*16).reshape(span,8,2)
    pages = take("<i2",32*16).reshape(32,8,2)
    lut = take("<u2",128)
    policy = take("u1",32)

    def project(inputs, mat, out_frac=10):
        values, scales = mat
        return shift((inputs.astype(np.int32)@values.T)*scales,28-adj-out_frac)

    def rms(x, index):
        eps = 42950
        sq = ((x*x).sum(1)<<16)//w + eps
        roots = np.array([math.isqrt(int(s)) for s in sq], dtype=np.int64)[:,None]
        inv = ((1<<32)+roots//2)//roots
        return clamp(shift(shift(x*inv,12)*weights[index],16))

    def exp_neg(delta, is_output):
        z = shift(delta * 47274, 17 if is_output else 16)
        divisor = 1 << np.minimum(z // 128, 32)
        top = lut[z%128] << (15 if is_output else 0)
        return (top + divisor//2)//divisor

    steps = np.arange(n)
    age = steps[:,None] - steps[None,:]
    visible = (age >= 0) & (age < span)
    c,s = local[steps%span].transpose(2,0,1)
    u,v = pages[(steps//span)%32].transpose(2,0,1)
    cos = shift(c*u-s*v,14)[:,None,:]
    sin = shift(c*v+s*u,14)[:,None,:]

    def rotate(x):
        a,b = np.split(x,2,axis=-1)
        return clamp(shift(np.concatenate((a*cos-b*sin, a*sin+b*cos),axis=-1),14))

    trace = np.zeros(n,dtype=record_format(layers, vocab))
    x = residual(shift(table[0][inputs]*table[1][inputs,None]*root_w,21-adj))
    for l,(qkv,out,fc1,fc2) in enumerate(blocks):
        z = clamp(project(rms(x,2*l),qkv)).reshape(n,h+2,16)
        z[:,:h+1] = rotate(z[:,:h+1])
        value = z[:,h:]
        peaks = np.maximum(abs(value).max(-1,keepdims=True),1)
        codes = (value*magnitude+peaks//2)//peaks
        trace["kv"]["codes"][:,l]=codes
        trace["kv"]["peaks"][:,l]=peaks[:,:,0]
        y = np.empty_like(z[:,:h])
        for head in range(h):
            dots = z[:,head] @ codes[:,0].T
            scores = clamp(shift(dots * peaks[:,0,0] * reciprocal,14+qbits))
            top = np.where(visible,scores,-32768).max(1,keepdims=True)
            delta = np.where(visible,top-scores,0)
            probs = np.where(visible,exp_neg(delta,False),0)
            den = probs.sum(1,keepdims=True)*magnitude
            tmp = probs @ (peaks[:,1]*codes[:,1])
            y[:,head] = clamp((tmp+den//2)//den)
        x = residual(x + project(y.reshape(n,-1),out,8))
        z = np.maximum(clamp(project(rms(x,2*l+1),fc1)),0)
        x = residual(x + project(z,fc2,8))

    unit = 1 << 52

    def select(logits):
        first = np.argmax(logits,axis=-1)
        masses = np.maximum(exp_neg(logits.max(1,keepdims=True)-logits,True),1)
        scale,rest = np.divmod(unit,masses.sum(1))
        return masses[steps,targets]*scale + (first == targets)*rest

    logits = clamp(project(rms(x,2*layers),table,9))
    trace["logits"] = logits
    plain = select(logits)
    base = select(clamp(shift(logits*temp,8)))
    bins,tickets = signals(inputs)
    a = policy[bins] if copy else np.zeros_like(base)
    hits = (tickets == targets[:,None]).sum(1)
    num = (256-a)*4*base + a*hits*unit
    return trace, np.column_stack((plain,base,num))


def record_format(layers, vocab):
    kv = np.dtype([("codes","i1",(2,16)), ("peaks","<u2",2)])
    return np.dtype([("kv",kv,layers), ("logits","<i2",vocab)])


def parity(cfg, rom, ids, tracefile, masses):
    expected, probs = dense(rom, ids)
    actual = np.fromfile(tracefile, dtype=record_format(cfg.depth, cfg.vocab))
    if actual.shape != expected.shape:
        raise ValueError("Truncated trace")
    unequal = lambda a,b: int(np.count_nonzero(a!=b))
    mismatch = dict(codes=unequal(expected["kv"]["codes"],actual["kv"]["codes"]),
                    peaks=unequal(expected["kv"]["peaks"],actual["kv"]["peaks"]),
                    logits=unequal(expected["logits"],actual["logits"]),
                    masses=unequal(probs,masses[:len(expected)]))
    if any(mismatch.values()):
        raise AssertionError(mismatch)
    return dict(inputs=len(actual), wraps=(len(actual)-1)//cfg.context,
                kv_bytes=actual["kv"].nbytes, logits=actual["logits"].size,
                mass_fields=probs.size, unequal=mismatch, passed=True)
