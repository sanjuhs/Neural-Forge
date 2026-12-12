"""Independent arithmetic oracles for the three memory-side primitives."""
from itertools import product
import math
from pathlib import Path
from random import Random

rng = Random(97531)


def fields(values, width):
    return sum((x & ((1 << width)-1)) << (i*width) for i,x in enumerate(values))


def unpack(word):
    result = []
    flags = 0
    for lane, byte in enumerate(word.to_bytes(4, "little")):
        if byte >= 243:
            flags |= 1 << lane
            result.extend([0]*5)
        else:
            for _ in range(5):
                byte, digit = divmod(byte, 3)
                result.append(digit-1)
    return fields(result, 2) | (flags<<40)


def ema_step(s, x, k):
    leak = math.copysign(math.floor(abs(s)/(2**k)+.5), s)
    return int(s - leak + x)


def ema():
    limits = (-32768, -32767, -255, -128, -65, -64, -1, 0, 1, 63, 64, 127, 32767)
    for k, s, code in product(range(8), limits, (-255, -1, 0, 1, 255)):
        yield k, (s, -1-s), (code, -code)
    # Both signs of every half-tie and its two neighbours.
    for k, sign, delta in product(range(1, 8), (-1, 1), (-1, 0, 1)):
        a = (1 << (k-1)) + delta
        yield k, (sign*a, sign*(a + (1<<k))), (0, 0)
    # Feedback traces use previous outputs as next inputs.
    for k in range(8):
        state = (0, 0)
        for _ in range(300):
            writes = (rng.randint(-255,255), rng.randint(-255,255))
            yield k, state, writes
            state = tuple(ema_step(s, x, k) for s,x in zip(state, writes))
    while True:
        yield rng.randrange(8), (rng.randint(-32768,32767), rng.randint(-32768,32767)), (
            rng.randint(-255,255), rng.randint(-255,255))


def stimuli():
    # Flags in descending significance: reset, valid, msb, lsb, first, last.
    yield 32, 0, 0, 0
    # Cancel an incomplete word then cancel a pending result.
    yield 24, 0, 65535, 0
    yield 32, 0, 0, 0
    yield 24, 0, 65535, 0
    yield 23, 0, 65535, 0
    yield 32, 0, 0, 0
    for bits in (4, 6, 8, 16):
        hi = (1 << (bits-1))-1
        for trial in range(64):
            words = 1 if trial < 48 else (4 if trial < 62 else 64)
            total = 0
            for block in range(words):
                coeff = [trial%4]*16 if trial < 20 else [rng.randrange(4) for _ in range(16)]
                x = [[-hi-1, -1, 0, 1, hi][trial//4]]*16 if trial < 20 else [
                    rng.randint(-hi-1,hi) for _ in range(16)]
                total += sum(a * (-3, -1, 1, 3)[c] for a,c in zip(x,coeff))
                for bit in reversed(range(bits)):
                    if rng.random() < .07:
                        yield 0, rng.getrandbits(32), rng.getrandbits(16), 0
                    first, last = block == 0, block+1 == words
                    flags = 16 | (8*(bit == bits-1)) | (4*(bit == 0)) | (2*first) | last
                    plane = fields([a >> bit for a in x], 1)
                    # Ignore the ROM input after MSB, forcing weight reuse.
                    word = fields(coeff,2) if bit == bits-1 else rng.getrandbits(32)
                    expected = ((1 << 32) | (total & 0xffffffff)) if bit == 0 and last else 0
                    yield flags, word, plane, expected
    yield 0, 0, 0, 0


def vectors():
    issued = pending = 0
    updates = ema()
    for flags, codes, plane, answer in stimuli():
        if flags & 32:
            pending = 0
        if flags & 16:
            k, state, writes = next(updates)
            issued += 1
        else:
            k, state, writes = 0, [0,0], [0,0]
        # Odd increments produce a permutation of all byte values on each lane.
        trits = fields([(issued*m + i) for i,m in enumerate((1,3,5,7))],8)
        result = [ema_step(s,x,k) for s,x in zip(state,writes)]
        yield (trits, unpack(trits), fields(state,16), fields(writes,9), k, fields(result,16),
               flags, codes, plane, pending)
        pending = answer
    assert issued >= 3000


if __name__ == "__main__":
    with Path("vectors.txt").open("w") as sink:
        for row in vectors():
            print(*(f"{v:x}" for v in row), file=sink)
