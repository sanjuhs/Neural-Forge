"""Generate independent per-cycle dot, flag and tag expectations for Icarus."""
import random
import sys

SEED = 119
rng = random.Random(SEED)
sink = open(sys.argv[1], "w", encoding="ascii")
pending = [None] * 5
slots = {}
counts = [0, 0]


def cycle(valid=False, w4=0, row=0, first=0, last=0, x=None, code=None, reset=False):
    if x is None:
        x = [rng.randint(-32768, 32767) for _ in range(16)]
    if code is None:
        code = rng.getrandbits(32)
    if reset:
        slots.clear()
        pending[:] = [None] * 5
    check = pending.pop(0)
    output = None
    if valid and not reset:
        if first:
            slots[row] = (w4, 0)
        mode, accum = slots[row]
        assert mode == w4
        bits = 4 if w4 else 2
        for i in range(32 // bits):
            index = (code >> (bits*i)) & ((1 << bits)-1)
            coeff = index-8 if w4 else [-3, -1, 1, 3][index]
            accum += coeff*x[i]
        assert -(2**31) <= accum < 2**31
        slots[row] = (mode, accum)
        if last:
            output = (w4, row, accum)
            del slots[row]
    pending.append(output)
    flags = (int(reset)<<8) | (int(valid)<<7) | (w4<<6) | (first<<5) | (last<<4) | row
    sample = sum((v & 65535) << (16*i) for i,v in enumerate(x))
    expected = 0
    if check:
        mode, tag, value = check
        counts[mode] += 1
        expected = (1<<37) | (mode<<36) | (tag<<32) | (value & 0xffffffff)
    print(f"{flags:03x} {code:08x} {sample:064x} {expected:010x}", file=sink)


cycle(reset=True)
for _ in range(4):
    cycle(True, first=1, last=1)
cycle(True, first=1, last=1, reset=True)  # Abort in-flight outputs.
for mode in range(2):
    for code in range(16):
        for corner in (-32768, -1, 0, 1, 32767):
            cycle(True, mode, code, 1, 1, [corner]*16, code*0x11111111)
    # Full-length consecutive same-row reductions.
    terms = 8 if mode else 16
    for i in range(1024//terms):
        cycle(True, mode, 2, i == 0, i == 1024//terms-1,
              [-32768]*16, 0x0)
    # One half of a 32-row projection slab, several input widths.
    for width in (128, 256, 640, 1024):
        for i in range(width//terms):
            values = [rng.randint(-32768, 32767) for _ in range(16)]
            for row in range(16):
                if rng.random() < .08:
                    cycle()
                cycle(True, mode, row, i == 0, i == width//terms-1, values)
for i in range(512):
    cycle(True, rng.randrange(2), i%16, 1, 1)
for _ in range(6):
    cycle()
sink.close()
print(f"Seed {SEED}. Expected W2 outputs {counts[0]}, W4 outputs {counts[1]}.")
