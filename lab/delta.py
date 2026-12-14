"""P6. Gated delta rule with a parallel chunk solve and optional local MQA."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from night_model import Student, HalfRMSNorm, quant, rope

LAYERS = {"splice": (2,), "hybrid": (0, 2, 4), "recurrent": (0, 1, 2, 3, 4)}
VARIANTS = list(LAYERS)
HEADS, KEY, VAL = 8, 8, 16
OUT = HEADS * VAL
IN = HEADS * (2 * KEY + VAL + 2)


def delta_scan(q, k, v, beta, log_decay, chunk=32):
    """Inputs [batch, head, time, channels], gates have one channel.

    Unroll a tile with the initial state as a symbolic variable. Each tile
    induces an affine state transition. Only tile boundaries are serial.
    """
    if chunk <= 0 or chunk & (chunk - 1):
        raise ValueError("expected a power-of-two chunk")
    b, h, n, d = q.shape
    e = v.shape[-1]
    size = (n + chunk - 1) // chunk

    def split(x):
        x = F.pad(x.float(), (0, 0, 0, size * chunk - n))
        return x.reshape(b*h, size, chunk, -1)

    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v, beta, log_decay = map(split, (q, k, v, beta, log_decay))
        g = log_decay.cumsum(-2)
        carry = g.exp()
        lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device)
        decay = (g - g.transpose(-1, -2)).masked_fill(~lower.tril(), -torch.inf).exp()
        kt = k.transpose(-1, -2)
        # L is strictly lower triangular. Solve (I-L)R = beta [v, g*k]
        # by (I+L)(I+L^2)(I+L^4)... since L^chunk = 0.
        power = (-beta * decay * (k @ kt)).tril(-1)
        coef = beta * torch.cat((v, carry * k), dim=-1)
        for i in range(chunk.bit_length()-1):
            coef = coef + power @ coef
            if i < chunk.bit_length()-2:
                power = power @ power
        value, key = coef.split((e, d), -1)
        last = (k * decay[..., -1, :, None]).transpose(-1, -2)
        writes = last @ value
        ident = torch.eye(d, device=q.device, dtype=q.dtype)
        matrix = carry[..., -1:, :] * ident - last @ key
        state = torch.zeros(b*h, d, e, device=q.device, dtype=q.dtype)
        states = [state]
        for i in range(size-1):
            state = torch.baddbmm(writes[:, i], matrix[:, i], state)
            states.append(state)
        state = torch.stack(states, 1)
        updates = value - key @ state
        y = (q @ state) * carry + ((q @ kt) * decay) @ updates
        return y.reshape(b, h, size*chunk, e)[:, :, :n]


class DeltaBlock(nn.Module):
    def __init__(self, cfg, original):
        super().__init__()
        self.cfg = cfg
        self.pre, self.post = original.pre, original.post
        self.up, self.down = original.up, original.down
        self.write = nn.Parameter(torch.randn(IN, cfg.width) / math.sqrt(cfg.width))
        self.read = nn.Parameter(torch.randn(cfg.width, OUT) / math.sqrt(2*cfg.depth*OUT))
        self.shift = nn.Parameter(torch.linspace(-.25, .75, cfg.width))
        self.out_norm = HalfRMSNorm(OUT, eps=1e-5)

    def forward(self, x, level):
        b, t = x.shape[:2]
        z = self.pre(x)
        prev = F.pad(z[:, :-1], (0, 0, 1, 0))
        z = z + self.shift.half().float() * prev
        z = F.linear(z, quant(self.write, 4, level))
        z = z.reshape(b, t, HEADS, -1).transpose(1, 2).float()
        q, k, v, gate, forget = z.split((KEY, KEY, VAL, 1, 1), dim=-1)
        q = F.normalize(F.silu(q), dim=-1, eps=1e-4)
        k = F.normalize(F.silu(k), dim=-1, eps=1e-4)
        y = delta_scan(q, k, v, gate.sigmoid(), F.logsigmoid(1.5-forget))
        y = self.out_norm(y.transpose(1, 2).reshape(b, t, OUT))
        x = x + F.linear(y, quant(self.read, 4, level))
        up = F.linear(self.post(x), quant(self.up, 2, level))
        return x + F.linear(F.relu(up), quant(self.down, 2, level))


def _validate(cfg, variant):
    fields = (cfg.width, cfg.depth, cfg.kv_dim, cfg.heads, cfg.ff, cfg.vocab,
              cfg.bits, cfg.attention_bits, cfg.down_bits or cfg.bits, cfg.embed_bits)
    if fields != (224, 5, 16, 12, 1184, 2048, 2, 4, 2, 4) or cfg.context > 144:
        raise ValueError("P6 expects D82 configuration with at most 144 context")
    if variant not in LAYERS:
        raise ValueError("Unknown delta variant")


class Branch(Student):
    """Replace a subset of D82 attention layers with gated delta updates."""

    def __init__(self, cfg, variant):
        _validate(cfg, variant)
        super().__init__(cfg)
        self.variant = variant
        for i in LAYERS[variant]:
            self.blocks[i] = DeltaBlock(cfg, self.blocks[i])

    @torch.no_grad()
    def init_d82(self, state_dict):
        """Copy all matching D82 parameters. Fresh delta blocks start near identity."""
        source = dict(state_dict)
        for i in LAYERS[self.variant]:
            for name, shape in (("qkv", (224, 224)), ("out", (224, 192))):
                key = f"blocks.{i}.{name}"
                if key not in source or tuple(source.pop(key).shape) != shape:
                    raise ValueError(f"Missing or malformed D82 tensor {key}")
        if "phase" not in source or tuple(source["phase"].shape) != (144, 8, 2):
            raise ValueError("Expected D82 phase table")
        source["phase"] = source["phase"][:self.cfg.context]
        fresh = self.state_dict()
        for i in LAYERS[self.variant]:
            for name in ("write", "read", "shift", "out_norm.weight"):
                key = f"blocks.{i}.{name}"
                if key in source:
                    raise ValueError("Expected a base D82 checkpoint")
                source[key] = fresh[key] * .05 if name == "read" else fresh[key]
        self.load_state_dict(source, strict=True)

    def forward(self, ids):
        b, t = ids.shape
        cfg = self.cfg
        level = self.q
        table = quant(self.table, 4, level)
        x = F.embedding(ids, table) * math.sqrt(cfg.width)
        phase, mask = self.phase[:t], None
        if t > cfg.context and self.variant != 'recurrent':
            from night_eval import _phase, page_table
            positions = torch.arange(t, device=ids.device)
            phase = _phase(self, positions, page_table(cfg).to(ids.device))
            age = positions[:, None] - positions[None, :]
            mask = (age >= 0) & (age < cfg.context)
        for block in self.blocks:
            if isinstance(block, DeltaBlock):
                x = block(x, level)
            elif mask is None:
                x = block(x, phase, level, level)
            else:
                z = F.linear(block.pre(x), quant(block.qkv, 4, level))
                z = z.view(b, t, cfg.heads+2, cfg.kv_dim).transpose(1, 2)
                q, k, v = z.split((cfg.heads, 1, 1), dim=1)
                q, k = rope(q, phase.to(z.dtype)), quant(rope(k, phase.to(z.dtype)), 8, level)
                y = F.scaled_dot_product_attention(q, k, quant(v, 8, level),
                                                   attn_mask=mask, enable_gqa=True)
                x = x + F.linear(y.transpose(1, 2).reshape(b, t, -1), quant(block.out, 4, level))
                up = F.linear(block.post(x), quant(block.up, 2, level))
                x = x + F.linear(F.relu(up), quant(block.down, 2, level))
        return F.linear(self.norm(x), table)


def cost(cfg, variant):
    """Replace attention service with serialized delta service in a D82 schedule."""
    from fixed.cost import schedule
    from night_cost import estimate, _matrix, words, ceildiv
    _validate(cfg, variant)
    n = len(LAYERS[variant])
    c = schedule(cfg, 12489, copy=False)
    base = estimate(cfg, 12489)['schedules'][-1]['cycles_breakdown']
    w, t = cfg.width, cfg.context
    old_in, old_out = (cfg.heads+2)*16, cfg.heads*16
    # Charge shifts, extra RMSNorm gains and 1 KiB activation LUT.
    rom_change = (IN + OUT - old_in - old_out) * w // 2 + 2*(IN-old_in+w+OUT)
    rom = c['rom_bytes'] + n*rom_change + 1024
    scratch = max(6144, c['sram']['shared'])
    sram = (cfg.depth-n)*36*t + n*(4*HEADS*KEY*VAL + 2*w) + scratch + 512
    # Retain all readout, FFN, residual and control charges, including page constants.
    adj = c['cycle_adjustments']
    old = (sum(base[k] for k in ['qkv','out','rotary_and_kv_quant','attention_sram',
                                  'attention_arithmetic']) +
           sum(adj[k] for k in ['shared_kv_saving','rotary_and_kv','attention',
                                 'normalize_values'])) // cfg.depth + old_in+w
    def project(rows, cols):
        m = _matrix(rows, cols, 4, engines=4, stride=1)
        return m['rom_cycles']+m['sram_reads']+2*rows+words(2*rows)
    replacement = (project(IN, w) + project(w, OUT) + words(2*w) +
                   12*HEADS*KEY*VAL + 24*HEADS*KEY + 8*OUT + 4*w + 2048)
    slabs = sum(ceildiv(rows,32) for _,rows,_,_ in cfg.matrices())
    slabs += n*(ceildiv(IN,32)-ceildiv(old_in,32))
    stalls = 9*slabs + (cfg.depth-n)*(cfg.heads//4)*(1+t)
    cycles = c['schedules'][-1]['scheduled_cycles'] + n*(replacement-old) + stalls
    return dict(rom_bytes=rom, sram_bytes=sram, cycles=cycles,
                assumptions="P6 standalone. 4 projection engines, int32 state, int16 prior input, "
                "12 clocks/cell plus gates, norms and stalls. QAT weights, floating state "
                "and nonlinearities in software. Fixed-point recurrence and timing unverified.")
