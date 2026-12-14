"""Packed cache accounting and independent trace verification.

Compile fixed/decoder.cpp with -DNF_KV4 or -DNF_KV6. The logical model ROM
is unchanged. Each trace record now contains two packed vectors and their two
Q10 peaks at 20 or 28 bytes per layer. Ordinary 36-byte tests stay separate.
"""
import numpy as np

from budget import screen
from fixed.cost import schedule as kv8_schedule
from fixed.reference import dense
from night_cost import ceildiv


def _packed_vector_bytes(kv_bits):
    if kv_bits not in (4, 6):
        raise ValueError("Expected 4 or 6 bits per packed cache code")
    return 2*kv_bits  # 16 channels


def schedule(cfg, decoder_bytes, copy=True, kv_bits=6):
    """Analytical cost at the same full-cache workload as fixed.cost.schedule."""
    if cfg.kv_dim != 16 or cfg.context > 256:
        raise ValueError("Packed KV requires 16 channels and at most 256 slots")
    vector_bytes = _packed_vector_bytes(kv_bits)
    slot_bytes = 2*vector_bytes+4
    cost = kv8_schedule(cfg, decoder_bytes, copy)
    # No change to the score tiles, output scratch, exponential LUT or copy ring.
    cost["sram"]["cache"] = slot_bytes * cfg.depth * cfg.context
    cost.update(screen(cost["rom_bytes"], sum(cost["sram"].values())))
    cost["kv_bits"] = kv_bits
    cost["slot_bytes"] = slot_bytes

    # Each packed K or V transfers in two or three x32 reads instead of four.
    # Keep one peak-pair read per pass. Reserve one cycle per vector unpack,
    # plus two cycles per vector packed at the write end.
    writes = 2 * cfg.depth
    tiles = ceildiv(cfg.heads, 4) * cfg.depth
    reads = 2 * tiles * cfg.context
    adjust = cost["cycle_adjustments"]
    adjust[f"kv{kv_bits}_fewer_words"] = -(4-vector_bytes//4)*(reads+writes)
    adjust[f"kv{kv_bits}_pack_unpack"] = reads + 2*writes
    slabs = sum(ceildiv(r,32) for _,r,_,_ in cfg.matrices())
    penalty = 9*slabs + tiles*(1+cfg.context)
    for row in cost["schedules"]:
        nominal = row["base_cycles"] + sum(adjust.values())
        stress = nominal + penalty
        row.update(scheduled_cycles=nominal, scheduled_tps=cost["clock_hz"]/nominal,
                   target_met=cost["memory_ok"] and nominal <= cost["cycle_limit"],
                   stress_cycles=stress, stress_tps=cost["clock_hz"]/stress,
                   stress_target_met=cost["memory_ok"] and stress <= cost["cycle_limit"])
    for key, flag in (("minimum_passing_engines", "target_met"),
                      ("minimum_stress_engines", "stress_target_met")):
        cost[key] = next((r["engines"] for r in cost["schedules"] if r[flag]), None)
    factor = "585 (512+64+8+1)" if kv_bits==4 else "1057 (1024+32+1)"
    cost["assumptions"].extend([
        f"Two {vector_bytes}-byte arrays with 16 signed codes per vector and two unsigned 16-bit Q10 peaks.",
        "16-lane pack/unpack wiring plus a 128-bit staging register outside SRAM.",
        "Charge two clocks per pack and one per unpack, on top of x32 word service.",
        f"Hardwired QK factor {factor} within the original score scaling stage.",
        f"{38+kv_bits}-bit truncated reciprocal with exact remainder correction, using existing helper.",
        "Stress adds nine clocks per matrix slab plus one per tile and tile position.",
    ])
    return cost


def parity(cfg, rom, ids, tracefile, masses, kv_bits=6):
    """Compare packed KV writes and streaming arithmetic to the NumPy oracle."""
    kv = np.dtype([("packed","u1",(2,_packed_vector_bytes(kv_bits))), ("peaks","<u2",2)])
    dtype = np.dtype([("kv",kv,cfg.depth), ("logits","<i2",cfg.vocab)])
    if tracefile.stat().st_size != (len(ids)-1)*dtype.itemsize:
        raise ValueError(f"Wrong {kv_bits}-bit trace length")
    actual = np.fromfile(tracefile, dtype=dtype)
    # Decode via a bit vector to avoid sharing C++ packing operations.
    bits = np.unpackbits(actual["kv"]["packed"], axis=-1, bitorder="little")
    weights = 1 << np.arange(kv_bits)
    weights[-1] *= -1  # two's-complement sign bit
    raw = bits.reshape(len(actual),cfg.depth,2,16,kv_bits) @ weights
    expected, probs = dense(rom, ids, kv_bits=kv_bits)
    observed = np.asarray(masses)[:len(expected)]
    if observed.shape != probs.shape:
        raise ValueError("Wrong probability array shape")
    def mismatch(a, b):
        return int(np.count_nonzero(a != b))
    unequal = dict(codes=mismatch(expected["kv"]["codes"],raw),
                   peaks=mismatch(expected["kv"]["peaks"],actual["kv"]["peaks"]),
                   logits=mismatch(expected["logits"],actual["logits"]),
                   masses=mismatch(probs,observed))
    if any(unequal.values()):
        raise AssertionError(unequal)
    return dict(inputs=len(actual), wraps=(len(actual)-1)//cfg.context, kv_bits=kv_bits,
                kv_bytes=actual["kv"].nbytes, logits=actual["logits"].size,
                mass_fields=probs.size, unequal=unequal, passed=True)
