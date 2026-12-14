"""GAT1. Calibrate agecopy against each candidate's neural logit deficit."""
import struct

import torch
from torch import nn

from lab import faststate


VARIANTS = ["margin", "clearance"]
# Upper endpoints in Q9 units, inclusive. Bin zero contains all peak ties.
EDGES = (0, 256, 512, 1024, 1792, 2816, 4096)
BINS = len(EDGES)+1
STATES = 16
# First FST1 group in each band. Narrower bands for low token IDs.
BANDS = {"margin": (0,1,2,4,8,12,16,24), "clearance": (0,1,4,8,16,24)}


def cost(cfg, variant):
    if variant not in VARIANTS:
        raise ValueError("Unsupported gate variant")
    result = faststate.cost(cfg,"agecopy")
    row_bytes = len(BANDS[variant])*STATES*BINS
    result["rom_bytes"] += (1+int(variant=="clearance"))*row_bytes
    result["cycles"] += cfg.vocab//2 + 10*(row_bytes//4)
    result["assumptions"] += (
        " One x32 SRAM pair per clock to find the top two raw scores. Only "
        "the selected confidence bank is read. Stage 128 gate bytes per "
        "band inside the existing 256-byte allowance.")
    return result


class Branch(nn.Module):
    def __init__(self,cfg,variant):
        super().__init__()
        cost(cfg,variant)
        self.vocab = cfg.vocab
        self.context = cfg.context
        self.variant = variant
        self.q = 1.
        self.token = nn.Parameter(torch.zeros(2,self.vocab))
        self.lookup = nn.Parameter(torch.zeros(STATES,faststate.CLASSES))
        banks = 1 + int(variant=="clearance")
        self.gate = nn.Parameter(torch.zeros(banks,STATES,BINS,len(BANDS[variant])))
        groups = torch.arange(self.vocab)//(self.vocab//faststate.CLASSES)
        bands = torch.bucketize(groups, torch.tensor(BANDS[variant][1:]), right=True)
        self.register_buffer("bands",bands,persistent=False)
        self.register_buffer("edges",torch.tensor(EDGES,dtype=torch.float32),persistent=False)

    def events(self,ids):
        return faststate._events(ids,self.context,self.vocab,True)

    @torch.no_grad()
    def indices(self,ids,raw_logits):
        if raw_logits.shape != (*ids.shape,self.vocab):
            raise ValueError("Expected [batch, time, vocabulary] logits")
        # Use the raw peak before modifying any candidate. Round each input
        # independently to the signed Q9 format used by the integer stream.
        logits = raw_logits.float().mul(512).round_().clamp_(-32768,32767)
        if self.variant=="clearance":
            best = logits.topk(2,dim=-1).values
            peak = best[...,:1]
            confident = (peak-best[...,1:]) >= 512
        else:
            peak = logits.amax(-1,keepdim=True)
        # Fused bank, evidence and deficit index into the expanded training LUT.
        index = torch.bucketize(logits.neg_().add_(peak), self.edges)
        if self.variant=="clearance":
            index.add_(confident*(STATES*BINS))
        index.add_(self.events(ids),alpha=BINS)
        return index

    def forward(self,ids,raw_logits):
        # Construct one small [banks*16*8,V] LUT. One gather per output.
        bias = faststate._quantize(self.token[0],self.q,6)
        reuse = faststate._quantize(self.token[1],self.q,5)
        base = faststate._quantize(self.lookup,self.q,9,16)
        base = base.repeat_interleave(self.vocab//faststate.CLASSES,dim=1)+bias
        base = torch.cat((base[:1],base[1:]+reuse),dim=0)
        gate = faststate._quantize(self.gate,self.q,5)
        table = base[None,:,None,:] + gate.index_select(-1,self.bands)
        index = self.indices(ids,raw_logits)
        return torch.gather(table.reshape(-1,self.vocab),0,
                            index.flatten(0,1)).reshape_as(index)

    def pack(self):
        return pack(self)


@torch.no_grad()
def pack(model):
    if model.q!=1 or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Expected hardened finite gate")
    out = bytearray(struct.pack("<4s6H", b"GAT1", VARIANTS.index(model.variant),
                                model.vocab,faststate.RING,model.context,
                                faststate.CLASSES,9))
    scales = torch.tensor([[64.],[32.]])
    rows = (model.token.cpu().float()*scales).round().clamp(-128,127)
    out.extend(rows.T.contiguous().to(torch.int8).numpy().tobytes())
    lut = (model.lookup.cpu().float()*512).round().clamp(-32768,32767)
    out.extend(lut.T.contiguous().short().numpy().astype("<i2").tobytes())
    gate = (model.gate.cpu().float()*32).round().clamp(-128,127)
    out.extend(gate.permute(0,3,1,2).contiguous().to(torch.int8).numpy().tobytes())
    if len(out)!=cost(model,model.variant)["rom_bytes"]:
        raise ValueError("Gate image size mismatch")
    return bytes(out)
