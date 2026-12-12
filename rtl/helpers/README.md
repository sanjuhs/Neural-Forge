# Integer decoder arithmetic on SKY130 HD

**Budget four projection engines for the next integration test.** For B2s the three-engine analytical schedule leaves 4,693 clocks out of 400,000. The [sensitivity calculation](margin.json) shows how easily that margin can disappear. A fourth engine adds about 0.0676 mm² of mapped cells. Confirm its ROM connections, steering logic and routing before choosing the final count.

The [RTL](helpers.sv) tests two assumptions from [the fixed-point cost model](../../fixed/cost.py). Eight signed lanes can process the two halves of a value weight in four issues per 16-channel head. A shared signed multiplier can also return one correctly rounded attention quotient every 11 clocks, provided the per-head reciprocal has already been computed.

## What was measured

The [replay receipt](evidence.json) covers 24,022 clocks at RTL and again on zero-delay SKY130 HD functional gates. Checks include 11,752 signed products, 716 query-key dots, 718 clamped scores, 1,718 exponentials, 592 value-sum reads and 376 normalized outputs. Independent Python expectations use full integer multiplication and division. Fifty-three of the quotients require the remainder increment. The synthetic cases include both signs, zero, endpoints, ties, output saturation, 256 cache slots, bubbles and a reset with work in flight.

For a model trace, [capture.py](capture.py) compiled [the integer decoder](../../fixed/decoder.cpp) twice, once unchanged and once with read-only probes in a temporary compilation. All 531 output mass fields matched. The input was BOS followed by deterministic synthetic token IDs. No held-out text or evaluation split entered the replay.

* At input position 176, just after the first cache wrap of B2s, the test replayed all 7,552 projection dot-by-scale products. Dot inputs for these products came from C++. The [projection tile](../README.md) has a separate test.
* For layer 3, heads 0–3, hardware replayed 704 dots, scores, exponentials and value weights, then 64 final sums and normalized values. The bench forwards the RTL dot into the helper, the product into the score or exponential block, a stored exponential back through the multiplier, and the resulting weight into the value lanes. The normalized output consumes the actual sum and denominator.
* A synchronous x32 memory model feeds the exponential table. The bench supplies K/V bytes, peaks, score differences and precomputed reciprocals. It checks scores before reusing the expected differences. The score buffer, peak finder, controller, reciprocal divider and other model layers remain outside this test. The replay clock count is a test length and cannot be converted to tokens per second.

### Isolated mapping

| Unit | Cells | Cell area (mm²) | Sequential area (mm²) | Setup slack (ns) | Hold slack (ns) |
|---|---:|---:|---:|---:|---:|
| Bare signed 32 × 18 multiplier | 3,449 | 0.027091 | 0.004444 | +17.1869 | +0.3156 |
| Shared helper including multiplier and quotient logic | 5,416 | 0.041332 | 0.009499 | +10.7261 | +0.3156 |
| Eight 16 × 8 lanes, queries and value accumulators | 21,612 | 0.263211 | 0.148773 | +13.4597 | +0.3156 |
| Score, exponential and denominator logic | 1,396 | 0.015480 | 0.007127 | +14.3600 | +0.3156 |

Use the last three rows for the hardware subtotal of **0.320023 mm²**. The first row is a standalone comparison. The 64 signed 48-bit value registers and 64 signed 16-bit query registers account for much of the attention tile's sequential area.

The mapping uses the same TT 1.80 V, 25 °C library as the [projection receipt](../evidence.json), a 25 ns ideal clock, 2 ns port delays, 150 ps input transitions and 10 fF output loads. A first synthesis attempt missed setup by 2.82 ns on a register-enable path. Each update can address 384 register bits. The final flow explicitly inserts library buffer trees after ABC mapping to limit each non-clock net to eight internal sink pins. These buffers are included in the cell count, area, OpenSTA analysis and gate replay. The script checks the Liberty area sum against Yosys.

The results describe standalone blocks. Cross-block paths, extracted wires, clock distribution, process corners, placement, power and energy remain unmeasured. In particular, the weight bypass and denominator paths need integrated timing analysis.

## Issue and width contracts

**Signed product.** A direct product accepted at rising edge E returns at E+2. New products may issue every edge. Use positive zero extension for unsigned 16-bit scales and peaks. The 50-bit result covers every input combination. For RMS normalization put the potentially 25-bit reciprocal on the wide side and the signed 18-bit residual on the narrow side. The B2s embedding scale times its square-root-width factor fits signed 32 bits. Wider models can exceed that range. Multiply the signed nibble by the scale first or handle the coefficient as unsigned before multiplying by the nibble.

**Attention tile.** Use slot `{head, half}`, with head 0–3 and half 0–1. Lane zero occupies the low bits. Reset flushes pending commands. Reload queries and assert first on the first high-limb issue of each slot. Query and value registers retain stale contents until initialized.

| Operation | Inputs | Effect |
|---|---|---|
| 0, LOAD | Slot, pair index 0–3, two int16 values | One x32 query write |
| 1, QK | Two successive half commands per head, eight signed K codes each | Signed 28-bit dot four edges after the second half |
| 2, LO | Slot, eight V codes and unsigned alpha | Save low-limb products |
| 3, HI | Same slot, V codes and alpha | Accumulate eight channels three edges later |

LO and HI form a pair. QK halves also form a pair. Bubbles are allowed inside pairs. An independent synchronous read returns one signed 48-bit channel and sees the old sum on a write collision.

For each value vector, alpha is the exponential times a peak, bounded by 2³⁰. Its low 16 bits can look negative. Interpret them as int16 and add bit 15 to the upper limb. The identity `alpha = signed_low + 65536 * corrected_high` then holds, and both operands fit int16. In the B2s trace 365 of 704 alphas needed this carry. Ignoring it would change actual model results.

**Score and exponentials.** Post-operation 0 converts the scaled dot to a signed Q8 score by multiplying by 129, rounding and clamping. Operations 1 and 2 consume the score or logit difference times 47,274. They emit a registered table address, wait for the x32 read and return Q15 attention or Q30 output mass two edges after acceptance. The attention path also stores the per-head weight and 24-bit exponential sum. The first position initializes that sum. Operation 3 bypasses the alpha product into the first LO issue and holds it through the other three commands.

**Normalized values.** An accepted `norm_start` occupies E through E+10, with no direct issues while busy. The next quotient can start at E+11. For a nonempty legal cache of at most 256 entries, the divisor d lies between 4,161,536 and 1,065,353,216, and the supplied reciprocal is floor(2⁴⁶/d). Its largest value, 16,909,320, requires **25 bits**. A 24-bit operand would truncate it. The helper accepts all 25 bits.

The numerator n adds the signed rounding bias to the magnitude of the value sum. The worst case is below 2⁴⁶. Split n and the reciprocal into low 17-bit limbs and upper limbs. Issue their four unsigned partial products on E through E+3 with zero extension, then recombine. On E+7 multiply the tentative quotient by d. Since n is below 2⁴⁶, the truncated reciprocal can underestimate the quotient by at most one. On E+10 use the remainder test, restore the sign and clamp. The 47-clock reciprocal generation itself remains an external assumption.

## Cycle and area sensitivity

The replay uses a complete four-head tile. Each cache position gets 16 clocks for QK and 28 for weighted values. This matches 11 arithmetic clocks per head per position in [the analytical schedule](../../fixed/cost.py).

* During QK, issue eight halves on edges 0–7. Dots feed the shared multiplier on 6, 8, 10 and 12. Scores commit on 9, 11, 13 and 15.
* During the value pass, issue four difference products on edges 0–3. The exponential block reads one x32 word per head. Alpha products issue on 6, 10, 14 and 18. The sixteen lane commands occupy 9–24. The last update commits on 27.
* Reading a first channel costs one startup edge. Overlap later reads with the previous 11-clock normalization. The model separately budgets cache and score traffic, including four LUT reads per position per tile. The replay overlaps those LUT reads with arithmetic. It establishes no throughput credit for that overlap.

The schedule assumes staging for at least one 128-bit K or V vector and its peak. Arbitrary short tiles need separate accounting. At three engines, B2s has 236 projection slabs and 16 complete four-head tiles spanning 2,816 tile positions. The middle scenario charges nine extra nonoverlapped clocks per slab for final projection latency, transfer, scaling and rounding, plus one initial read per tile. The final scenario adds a single stall at each tile position. These are sensitivity tests. Some drain clocks may already fit inside the base row budget.

| Engines | Mapped subset (mm²) | Base cycles | With drains | With drains and stalls | Margin against 400,000 |
|---|---:|---:|---:|---:|---:|
| 3 | 0.522917 | 395,307 | 397,447 | 400,263 | −263 |
| 4 | 0.590548 | 368,236 | 370,376 | 373,192 | +26,808 |

Assuming a 10 mm² user area and the estimated 5.624711 mm² macro outlines, 4.375289 mm² remain before halos and channels. At illustrative 50% cell utilization the four-engine subset leaves **1.5971 mm² of cell area** for uncounted logic. The [margin file](margin.json) also gives 40% and 60% scenarios. Controller, bank selection and buses, activation staging, serial divider and square root, normalization, phase and cache conversion, suffix sampling and I/O all need integration. Fitting these cells and routing around 80 memory macros is still an open question.

## Reproduce

Use the repository root, Python 3.12, Icarus 12.0 and a fresh build directory. The optional ROM trace uses a C++20 compiler. For mapping, use Yosys 0.52 with ABC, OpenSTA 2.0.17 and the [pinned public library](../README.md). The model trace expects a logical fixed-point ROM from `fixed.study`. Its development JSON is needed only for the margin calculation.

```sh
python -m unittest rtl.helpers.test_helpers -v
bash rtl/helpers/check.sh runs/helper-rtl
ROM=runs/fixed/B2s.bin LIB=runs/lib/sky130_fd_sc_hd__tt_025C_1v80.lib \
  bash rtl/helpers/check.sh runs/helper-map
python rtl/helpers/margin.py runs/fixed/B2s.json \
  --receipt runs/helper-map/evidence.json > runs/helper-map/margin.json
```

Omitting ROM runs synthetic cases only. Omitting LIB stops after RTL replay. The mapping run emits the netlists, timing logs, stimulus, gate results and evidence in the build directory. The margin script requires a matching development report and traced ROM.
