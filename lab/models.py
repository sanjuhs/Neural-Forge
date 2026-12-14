"""Additional predictors using the D82 packed-weight arithmetic for development."""
from dataclasses import replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from night_model import Config, Student, quant, rope
from night_eval import _phase, page_table
from lab import delta, fsm

D82 = Config(vocab=2048, width=224, depth=5, heads=12, kv_dim=16, ff=1184,
             context=144, bits=2, embed_bits=4, attention_bits=4, down_bits=2)


class Counts(nn.Module):
    """P4. Learned residual log-odds from per-story saturating counters."""
    def __init__(self):
        super().__init__()
        self.adjust = nn.Parameter(torch.zeros(2,2048))
        self.q = 1.

    def forward(self, ids):
        # Dense expansion only for GPU training. Inference only stores 2048 bytes.
        counts = torch.zeros((*ids.shape,2048),device=ids.device)
        counts.scatter_(-1,ids[...,None],1)
        levels = torch.floor(torch.log2(counts.cumsum(1).clamp_(max=255)+1))
        hard = (self.adjust.detach()*128).round().clamp(-128,127)/128
        bias, slope = self.adjust + self.q*(hard-self.adjust.detach())
        return bias + slope*levels

    def pack(self):
        return (self.adjust.detach().cpu()*128).round().clamp(-128,127).to(torch.int8).numpy().tobytes()


class Rolling(Student):
    """Same quantizer as D82 with selectable KV precision and bounded attention."""
    def __init__(self, cfg, kv):
        super().__init__(cfg)
        self.kv=kv

    def forward(self, ids):
        b,t=ids.shape
        cfg,level=self.cfg,self.q
        table=quant(self.table,4,level)
        x=F.embedding(ids,table)*math.sqrt(cfg.width)
        mask=None
        phase=self.phase[:t]
        if t>cfg.context:
            steps=torch.arange(t,device=ids.device)
            phase=_phase(self,steps,page_table(cfg).to(ids.device))
            age=steps[:,None]-steps[None,:]
            mask=(age>=0)&(age<cfg.context)
        for block in self.blocks:
            z=F.linear(block.pre(x),quant(block.qkv,4,level))
            q,k,v=z.view(b,t,cfg.heads+2,cfg.kv_dim).transpose(1,2).split((cfg.heads,1,1),1)
            q=rope(q,phase.to(z.dtype))
            k=quant(rope(k,phase.to(z.dtype)),self.kv,level)
            y=F.scaled_dot_product_attention(q,k,quant(v,self.kv,level),attn_mask=mask,
                                             is_causal=mask is None,enable_gqa=True)
            x=x+F.linear(y.transpose(1,2).reshape(b,t,-1),quant(block.out,4,level))
            x=x+F.linear(F.relu(F.linear(block.post(x),quant(block.up,2,level))),
                         quant(block.down,2,level))
        return F.linear(self.norm(x),table)


class System(nn.Module):
    def __init__(self, plan, base=None):
        super().__init__()
        self.plan = plan
        cfg=self.cfg=replace(D82,context=plan['context'],**plan.get('shape',{}))
        variant=plan['variant']
        self.side=self.net=None
        self.frozen=plan.get('freeze',False)
        if variant in fsm.VARIANTS:
            self.side=fsm.Branch(cfg,variant)
        elif variant in ('slow128','mixed128','slow8','slowpair8'):
            from lab.slow import Branch
            self.side=Branch(cfg,variant)
        elif variant in ('margin','clearance'):
            from lab.gate import Branch
            self.side=Branch(cfg,variant)
        elif variant in ("agecopy","agecount"):
            from lab.faststate import Branch
            self.side=Branch(cfg,variant)
        elif variant in ('cast','dialog'):
            from lab.role_net import Branch
            self.side=Branch(cfg,variant)
        elif variant in ('keycount','writecount'):
            from lab.memory import Branch
            self.side=Branch(cfg,variant)
        elif variant=='counts':
            self.side=Counts()
        elif variant not in (*delta.VARIANTS,'plain'):
            raise ValueError(variant)
        if variant in delta.VARIANTS:
            self.net=delta.Branch(cfg,variant)
            if base is not None:
                self.net.init_d82(base)
        elif plan.get('scale'):
            if plan['scale'] in ('swap','sparse'):
                from lab.refine import Branch
            else:
                from lab.scale import Branch
            self.net=Branch(cfg,plan.get('kv',8),plan['scale'])
            if base is not None:
                self.net.init_d82(base)
            if self.frozen:
                self.net.requires_grad_(False)
        elif not plan.get('solo'):
            self.net=Rolling(cfg,plan.get('kv',8))
            if base is not None:
                self.net.load_state_dict(dict(base,phase=self.net.phase))
            if self.frozen:
                self.net.requires_grad_(False)
        if not self.net and not self.side:
            raise ValueError(variant)

    def harden(self, q):
        if self.net:
            self.net.q=1. if self.plan.get('transfer') else q
        if self.side:
            self.side.q=q

    def forward(self, ids):
        out=self.net(ids) if self.net else 0
        if self.plan['variant'] in ('margin','clearance'):
            return out+self.side(ids,out)
        return out+self.side(ids) if self.side else out
