"""SRAM use and analytical full-step schedule for the C++ integer decoder."""
from budget import CYCLE_LIMIT, screen
from night_adapt import hardware
from night_cost import estimate, words, ceildiv

EXP_SIZE = 128
HEADER = 32
POLICY = 32
D = 16
TILE = 4


def storage(cfg, decoder_bytes):
    w, h, t = cfg.width, cfg.heads, cfg.context
    extra = dict(descriptor=HEADER, page_table=32*D*2, exp_table=2*EXP_SIZE,
                 copy_policy=POLICY, decoder=decoder_bytes)
    scratch = dict(attention=2*(2*w+max(w,h*D)+(h+2)*D+min(h,TILE)*t),
                   ffn=2*(3*w+cfg.ff), final=2*(w+cfg.vocab))
    sram = dict(cache=36*cfg.depth*t, exp_table=2*EXP_SIZE, copy_ring=256,
                shared=max(scratch.values()))
    cost = screen(cfg.budget(0)["rom_bytes"]+sum(extra.values()), sum(sram.values()))
    return dict(**cost, model_bytes=cfg.budget(0)["rom_bytes"], other_rom=extra, sram=sram,
                scratch_alternatives=scratch)


def schedule(cfg, decoder_bytes, copy=True):
    """Replace one-head traffic with four-head tiles and charge integer helpers."""
    cost = storage(cfg, decoder_bytes)
    base = estimate(cfg, sum(cost["other_rom"].values()))
    if cfg.kv_dim != D or base["word_padding_bytes"]:
        raise ValueError("Require KV16 and word-aligned rows")
    w,h,t,l,v = cfg.width,cfg.heads,cfg.context,cfg.depth,cfg.vocab
    # K and V read separately, each accompanied by one x32 peak pair.
    # Instead of storing probabilities in SRAM, reuse that traffic budget
    # for a single 16-bit exp LUT read per score (one per SRAM clock).
    terms = dict(
        shared_kv_saving=-l*(h-ceildiv(h,TILE))*t*2*(1+words(D)),
        # One extra scaled dot epilogue cycle per row.
        projection=sum(r for _,r,_,_ in cfg.matrices()),
        # Serial width divide, bit-pair sqrt and reciprocal. RMS uses one
        # more multiply per element than the base two-cycle schedule.
        norm=(2*l+1)*(56+26+34-32+w),
        # One x32 word per residual (two guard bits). Extra traffic at
        # embedding, every out/down read and write, and both norm reads.
        residual=words(2*w)+2*l*w+(2*l+1)*w,
        page=10*words(2*D)+D*4+16,
        # Two extra clocks per rotary output plus 24 cycles per K/V
        # component quotient and raw Q/K/V scratch read/write allowance.
        rotary_and_kv=l*(2*(h+1)*D+24*2*D+2*(h+2)*D),
        # QK scale multiply, shift/add, extra exp stage, V peak multiply,
        # then two extra passes of 8 lanes for the upper half of alpha.
        attention=l*h*t*6,
        # 47-bit reciprocal and 11 cycles for each corrected 46x25 multiply,
        # subtracting the base reciprocal and vector scaling allowance.
        normalize_values=l*h*(47+11*D-32-D),
        # Store raw logits, scale in place, read twice; two integer exp
        # scans cost four cycles each, including a serial table read.
        sample=5*words(2*v)+v+8*v+2*54,
        suffix=hardware()["extra_cycles_worst"] if copy else 0)
    rows = []
    for b in base["schedules"]:
        n = b["scheduled_cycles"]+sum(terms.values())
        rows.append(dict(engines=b["engines"], base_cycles=b["scheduled_cycles"],
                         scheduled_cycles=n, scheduled_tps=base["clock_hz"]/n,
                         target_met=n<=CYCLE_LIMIT and cost["memory_ok"]))
    first = next((x["engines"] for x in rows if x["target_met"]), None)
    return dict(**cost, clock_hz=base["clock_hz"], cycle_limit=CYCLE_LIMIT,
                minimum_passing_engines=first, schedules=rows, cycle_adjustments=terms,
                assumptions=[
                    "Analytical one-token calculation with a full ring. No timing or physical signoff.",
                    "Inherits night_cost x32 ROM striping, issue interval 10 and one SRAM port.",
                    "Preload 256-byte exponent table once at boot. No external lookups.",
                    "Four query heads share K/V. Store scores in SRAM; consume probabilities directly.",
                    "Eight 16 by 8 attention multipliers, one pipelined 32 by 18 helper multiplier.",
                    "Serial divider, integer root and shifter. Additional row scale cycle per row.",
                    "Registers outside SRAM for 64 value sums (48 bits), 64 queries (16 bits),",
                    "32 dot accumulators, scale and input staging, phase, tickets, PRNG and control.",
                    "Two complete mass scans, no rejection loop. PRNG and control in base 1024 clocks.",
                    "No power, logic area, I/O stalls or boot latency in steady-state throughput."
                ])
