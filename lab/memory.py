"""P5 input-dependent finite memory for residual Q9 logits.

Given a prefix, a learned transition contributes zero to three counts for
each past occurrence of a candidate token. The counter saturates at three.
Over the bounded suffix, adding nonnegative increments and saturating at the
end exactly matches saturating after every transition. This lets the GPU
train all prefix states in parallel. The streaming version lives in memory.hpp.
"""
import math
import struct

import torch
from torch import nn
import torch.nn.functional as F


VARIANTS = ["writecount", "keycount"]
RING = 352
GROUPS = 32
LEVELS = 16
NKEYS = 4


def cost(cfg, variant):
    v = cfg.vocab
    if variant not in VARIANTS or not 0 < v <= 2048 or v % GROUPS:
        raise ValueError("Unsupported memory variant or vocabulary")
    if not 0 < cfg.context < RING-2:
        raise ValueError("Expected attention context shorter than memory")
    return dict(
        rom_bytes=16 + 3*v + GROUPS*LEVELS*2,
        sram_bytes=RING*2 + (v//4)*3 + 256,
        cycles=512 + 10 + RING*16 + v*5 + GROUPS*80,
        assumptions="352 packed symbols with learned actions, 6 bits per output "
                    "for evidence and count, group staging. Serial ten-clock x32 "
                    "reads, 16 clocks per memory event, in-place Q9 logits. "
                    "Excludes common decoder, mixer and sampling.")


def _ste(x, discrete, q):
    if q == 1:
        return discrete + (x-x.detach()) if x.requires_grad else discrete
    return x + q*(discrete-x.detach())


def _signed(x, scale, q):
    rounded = (x.detach()*scale).round().clamp(-128,127)/scale
    return _ste(x, rounded, q)


@torch.no_grad()
def _history(ids, vocab, context):
    """Make agecopy evidence, a causal live mask and a one-token shift."""
    b, t = ids.shape
    pos = torch.arange(t, device=ids.device)
    lag = pos[:,None]-pos[None,:]+1
    segments = (ids==0).cumsum(1)
    live = ((lag > 0) & (lag <= RING-2) & (ids[:,None,:] != 0)
            & (segments[:,:,None] == segments[:,None,:]))
    padded = F.pad(ids,(2,0))
    one, two = padded[:,1:-1], padded[:,:-2]
    same = (ids[:,:,None] != 0) & (ids[:,:,None] == one[:,None,:])
    both = same & (one[:,:,None] != 0) & (one[:,:,None] == two[:,None,:])
    age = 1 + (lag<=context).short() + (lag<=48) + (lag<=12) + (lag<=2)
    code = (age + 5*(same.short()+both))*live
    index = ids[:,None,:].expand(b,t,t)
    state = torch.zeros((b,t,vocab),device=ids.device,dtype=torch.int32)
    state.scatter_reduce_(2,index,code.int(),reduce="amax")
    return state.long(), live, one, index


class Branch(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        cost(cfg, variant)
        self.vocab = cfg.vocab
        self.context = cfg.context
        self.variant = variant
        self.q = 1.
        self.token = nn.Parameter(torch.zeros(2,self.vocab))
        self.lookup = nn.Parameter(torch.zeros(LEVELS,GROUPS))
        self.gain = nn.Parameter(torch.full((LEVELS,GROUPS),1/16))
        if variant == "writecount":
            self.action = nn.Parameter(torch.zeros(self.vocab,NKEYS))
        else:
            # Begin with one common matching bit, plus asymmetric latent bits
            # with nonzero gradients. One occurrence initially adds one count.
            i = torch.arange(self.vocab)
            bits = torch.zeros((self.vocab,2*NKEYS))
            bits[:,0] = bits[:,4] = 1
            bits[:,1] = i % 2
            bits[:,2] = (i//2) % 2
            bits[:,7] = (i//4) % 2
            self.action = nn.Parameter((bits-.5)*.16)

    def actions(self):
        if self.variant == "writecount":
            x = 3*torch.sigmoid(4*self.action-math.log(2.))
            return _ste(x,x.detach().round(),self.q)
        x = torch.sigmoid(4*self.action)
        return _ste(x,(self.action.detach()>0).float(),self.q)

    def events(self, ids):
        state, live, predecessor, index = _history(ids,self.vocab,self.context)
        actions = self.actions()
        if self.variant == "writecount":
            # Read one learned, two-bit increment from the preceding token.
            group = ids // (self.vocab//NKEYS)
            inc = actions[predecessor,group][:,None,:]
        else:
            # At q=1 this product is popcount(key & query), from 0 to 4.
            keys = actions[predecessor,:NKEYS]
            queries = actions[ids,NKEYS:]
            inc = torch.bmm(queries,keys.transpose(1,2)).float()
        count = torch.zeros(state.shape,dtype=torch.float32,device=ids.device)
        count.scatter_add_(2,index,inc*live)
        return state, count.clamp_max_(3.)

    def forward(self, ids):
        state, count = self.events(ids)
        bias = _signed(self.token[0],64,self.q)
        reuse = _signed(self.token[1],32,self.q)
        step = self.vocab//GROUPS
        base = _signed(self.lookup,32,self.q).repeat_interleave(step,dim=1)+bias
        slope = _signed(self.gain,64,self.q).repeat_interleave(step,dim=1)
        # Center the count term on one occurrence. Zero state has zero count.
        base = torch.cat((base[:1],base[1:]+reuse-slope[1:]),dim=0)
        index = state.flatten(0,1)
        return torch.addcmul(torch.gather(base,0,index),count.flatten(0,1),
                             torch.gather(slope,0,index)).reshape_as(state)

    def pack(self):
        return pack(self)


@torch.no_grad()
def pack(model):
    if model.q != 1 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Expected hardened finite memory")
    out = bytearray(struct.pack("<4s6H", b"MEM1", VARIANTS.index(model.variant),
                                model.vocab,RING,model.context,GROUPS,9))

    def signed(t, scale):
        return (t.detach().float().cpu()*scale).round().clamp(-128,127).to(torch.int8)

    tokens = torch.stack((signed(model.token[0],64), signed(model.token[1],32)),dim=1)
    out.extend(tokens.numpy().tobytes())
    acts = model.actions().cpu().long()
    shifts = torch.arange(acts.shape[1])*(2 if model.variant=="writecount" else 1)
    out.extend((acts << shifts).sum(dim=1).byte().numpy().tobytes())
    lut = torch.stack((signed(model.lookup,32).T, signed(model.gain,64).T),dim=2)
    out.extend(lut.numpy().tobytes())
    if len(out) != cost(model, model.variant)["rom_bytes"]:
        raise ValueError("Memory image size mismatch")
    return bytes(out)
