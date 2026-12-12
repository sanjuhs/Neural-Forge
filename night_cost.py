"""Analytical whole-token SKY130 screen for night_model, without place-and-route.

The schedule models a full KV cache at one decoding step. It assumes the
cache is already populated, with no re-prefill, and does not model training.
"""
import argparse
from dataclasses import asdict
import json

from budget import CYCLE_LIMIT, screen

CLOCK_HZ = 40_000_000
BANK_PERIOD = 10  # Nine idle clocks between issues to one x32 bank.
TILE = 32
MAX_PIECE = 32


def ceildiv(a, b):
    return (a + b - 1) // b


def words(n):
    return ceildiv(n, 4)


def _matrix(rows, cols, bits, engines, stride):
    """Store one slab's 16-bit row scales, then interleave words over its rows.

    Each x32 weight broadcast group shares 32/bits input values. A slab
    replays the source vector once into local staging via the single SRAM
    port and retires one scaled row per clock. No ROM/SRAM overlap.
    """
    groups = ceildiv(cols * bits, 32)
    scales = rom = cycles = 0
    for start in range(0, rows, TILE):
        n = min(TILE, rows - start)
        scales += words(2*n)
        rom += n * groups
        cycles += stride * (ceildiv(words(2*n), engines) + groups * ceildiv(n, engines))
    return dict(rom_words=rom + scales, rom_cycles=cycles + BANK_PERIOD - 1,
                sram_reads=ceildiv(rows, TILE)*words(2*cols), row_cycles=rows)


def _schedule(cfg, banks, requested):
    # Stripe consecutive words across all banks. Rate-limit to guarantee
    # independent cooldown even on the final wrap. Small arrays issue singly.
    engines = max(1, min(requested, banks // BANK_PERIOD))
    stride = BANK_PERIOD if banks < BANK_PERIOD else 1
    w, h, d, t, l = cfg.width, cfg.heads, cfg.kv_dim, cfg.context, cfg.depth
    output = {}
    streamed = 0
    sram = 0
    readout = 0
    for name, r, c, b in cfg.matrices():
        m = _matrix(r, c, b, engines, stride)
        streamed += m["rom_words"]
        sram += m["sram_reads"]
        if name == "table":
            readout = m["rom_cycles"] + m["sram_reads"] + r
            output["tied_output_head"] = readout
            continue
        key = name.rsplit(".", 1)[1]
        # Query to scratch, K/V handled in cache service. Residuals on out
        # and down need one extra vector read. ReLU fused into up.
        traffic = words(2*h*d if key == "qkv" else 2*r)
        if key in ("out", "down"):
            traffic += words(2*w)
        sram += traffic
        output[key] = output.get(key, 0) + m["rom_cycles"] + m["sram_reads"] + r + traffic

    # One code lookup and one text emission. These strided reads assume
    # no bank-level parallelism, including offset and unaligned tail reads.
    lookup = ceildiv(w*cfg.embed_bits, 32) + 1
    decode = 2 + words(MAX_PIECE + 3)
    streamed += lookup + decode
    output["embedding_and_emit"] = BANK_PERIOD*(lookup+decode) + w + words(2*w)
    sram += words(2*w)
    n_norm = 2*l + 1
    norm_words = words(2*w)
    streamed += n_norm*norm_words + l*words(2*d)
    norm_ram = n_norm*3*norm_words  # Sum of squares, reread, write normalized vector.
    sram += norm_ram
    output["norm"] = norm_ram + n_norm*(
        BANK_PERIOD-1 + stride*ceildiv(norm_words, engines) + 2*w + 32)
    output["rotary_and_kv_quant"] = l*(
        BANK_PERIOD-1 + stride*ceildiv(words(2*d), engines) + (h+1)*d + 4*d)

    # Cache layout holds one x32 K/V scale pair and packs each int8 vector.
    # One head at a time, two sweeps. Read K and V separately and fetch the
    # paired scales again on the V sweep. Scores and probabilities each
    # make one write + one read via the same SRAM port.
    cache = l * (1 + words(2*d) + h*t*2*(1 + words(d)))
    score = l*h*4*words(2*t)
    query_out = l*2*words(2*h*d)
    sram += cache + score + query_out
    output["attention_sram"] = cache + score + query_out
    # Per-head QK then PV at 8 lanes, one exp per clock, one reciprocal
    # and normalization of the result vector. No overlap with memory.
    output["attention_arithmetic"] = l*h*(2*t*ceildiv(d, 8) + t + 32 + d)
    output["sampler_control"] = 1024
    cycles = sum(output.values())
    # Interface-only lower bound for this number of reads under full reuse
    # of the tied lookup row. The required matrix weights and row scales
    # alone must cross the bus. Allow perfect overlap with other work.
    required = sum(ceildiv(r*c*b, 32) + words(2*r) for _,r,c,b in cfg.matrices())
    lower = max(ceildiv(required, requested), (ceildiv(required, banks)-1)*BANK_PERIOD + 1)
    return dict(engines=requested, usable_engines=engines, optimistic_cycles=lower,
                scheduled_cycles=cycles, scheduled_tps=CLOCK_HZ/cycles,
                target_met=cycles <= CYCLE_LIMIT, readout_cycles=readout,
                rom_words=streamed, sram_words=sram, cache_words=cache,
                cycles_breakdown=output)


def estimate(cfg, tokenizer_bytes):
    """Return JSON-ready estimates. The target test is conditional on the model."""
    payload = cfg.budget(tokenizer_bytes)
    # Each physical row starts on a word, so unusual widths can cost more
    # than the tightly packed file. Preserve the tight size for comparison.
    padding = sum(r*words(c*b//8)*4 - r*c*b//8 + words(r*2)*4 - r*2
                  for _,r,c,b in cfg.matrices())
    plan = screen(payload["rom_bytes"] + padding, payload["sram_bytes"])
    schedules = [_schedule(cfg, plan["rom_banks"], n) for n in range(1,5)]
    return dict(config=asdict(cfg), **plan, packed_bytes=payload["rom_bytes"],
                word_padding_bytes=padding, cache_bytes=payload["cache_bytes"],
                scratch_bytes=payload["scratch_bytes"], cycles_target=CYCLE_LIMIT,
                clock_hz=CLOCK_HZ, cache_tokens=cfg.context, schedules=schedules,
                assumptions=[
                    "Analytical full-cache step with no context rebuild. No timing or area signoff.",
                    "32-bit reads, one SRAM port, separate ROM and SRAM epochs. Bank issue interval 10.",
                    "Repack matrices by 32-row slabs. Read each activation vector once per slab.",
                    "Each engine consumes a packed word per cycle. Broadcast activation group.",
                    "32 accumulator registers plus row scales, lane inputs and attention registers outside SRAM.",
                    "16-bit activation scratch and one attention head at a time, 8 attention lanes.",
                    "One row retired per clock including a streaming top-k reduction on the head.",
                    "32 clocks per reciprocal, 1024 for sampling and control. Text piece up to 32 bytes.",
                    "Optimistic bound counts only matrix and scale reads. Target flags test cycles alone.",
                    "No allowance for unplanned stalls, logic area, physical timing, power or I/O backpressure."
                ])


if __name__ == "__main__":
    from night_model import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=json.loads, default={}, help="JSON Config overrides")
    parser.add_argument("--tokenizer-bytes", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(estimate(Config(**args.config), args.tokenizer_bytes), indent=2))
