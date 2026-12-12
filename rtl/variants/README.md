# Three SKY130 memory-side experiments

**Use a shared five-trit decoder for ternary matrices, retain parallel compute for W2 at 16-bit activations, and evaluate shift-EMA beside one x32 SRAM port.** These choices follow from testing the arithmetic blocks. Their integration with memory, routing and the language model still needs validation.

## Measured on the same library

The [new synthesis receipt](evidence.json) and [parallel projection receipt](../evidence.json) use SKY130 HD, TT, 25 °C, 1.80 V. OpenSTA uses a 25 ns ideal clock, 2 ns port delays, 150 ps input transitions and 10 fF output loads. Areas are sums of mapped cells. Setup and hold slacks are isolated estimates without placement, extracted interconnect or skew. These values do not establish macro dimensions, safe clock frequency, energy or full-chip feasibility.

| Unit | Work per accepted input | Cells | Area (mm²) | Setup slack (ns) | Hold slack (ns) |
|---|---|---:|---:|---:|---:|
| Five trits per byte, four lanes | 20 ternary weights per word | 1,608 | 0.009719 | +20.3583 | +2.0628 |
| Shift-EMA pair | Two 16-bit state updates | 700 | 0.005753 | +13.4399 | +2.0611 |
| Serial W2 | One bit plane across 16 columns | 661 | 0.007141 | +14.9960 | +0.4331 |
| [Parallel W2/W4](../projection.sv) | One word, 16 W2 or 8 W4 columns | 7,351 | 0.067631 | +14.9641 | +0.3156 |

The RTL and functional gate netlists matched the same 8,455 clocks, including 7,891 decoder words, 7,891 pairs of state updates and 256 completed serial dot products. Yosys SAT also proved the shift update and sign extension for **all** signed 16-bit state pairs, 9-bit writes and shared shifts at a valid edge using an independent signed-division identity. The other blocks use simulation only.

## Five trits per byte

Store the least significant digit first and map −1, 0, +1 to base-three digits 0, 1, 2. The registered decoder consumes four bytes per clock and returns signed two-bit values in the same lane order. Each reserved byte from 243 to 255 raises its lane flag and produces five zeros. The test visits every byte on every lane. The software loader rejects reserved bytes and nonzero padding.

The raw stream uses 1.6 bits per weight before padding. That saves 20% of ternary weight bytes or allows 25% more ternary weights per byte. The [trial 004 image](packing.json) had 524,288 ternary weights and 131,328 other bytes. Rounding each 512-column row up to an x32 word gave the following measured round trip.

| Representation | Mixer bytes | Total bytes | 16 KiB banks |
|---|---:|---:|---:|
| Two bits per trit | 131,072 | 262,400 | 17 |
| Five trits per byte | 106,496 | 237,824 | 15 |

Decompression recovered the original image byte for byte. Savings were 18.75% on the body and 9.37% on the entire image. At the project outline of 0.0649 mm² per ROM, two fewer banks free 0.1298 mm² before placement effects. One shared decoder costs just under 0.010 mm² in mapped cells. Putting a decoder at **every** one of 15 banks would cost about 0.146 mm² even before routing. The table and readout need no decoder.

This format is specific to three levels. The night student uses four distinct W2 levels. Changing those weights would require new training and a new score. A trit consumer must implement zero-valued terms and either handle 20 lanes directly or stage them into smaller groups. The parallel W2 block interprets its two-bit fields differently.

## Serial W2

A word contains sixteen two-bit fields, mapped to −3, −1, +1, +3. Present the signed activation planes most significant bit first, with one bit per column. The engine captures the weight word on `msb` and ignores further ROM data for that group. It subtracts the sign-plane sum, then doubles and adds each subsequent plane. On `lsb`, mark whether this group starts or ends a row. The result commits on the following rising edge. Input bubbles hold the bit accumulator. Keep row partial sums in signed 32-bit range. Apply the per-row scale, the activation scale and the factor ½ externally.

A single serial engine processes one row at a time. The table gives the ideal replication required to sustain one x32 W2 word per clock with independent rows, assuming enough input bandwidth and no bubbles.

| Signed input bits | Engines | Combined cell area (mm²) | Relative to one parallel engine |
|---:|---:|---:|---:|
| 4 | 4 | 0.02856 | 0.42× |
| 6 | 6 | 0.04284 | 0.63× |
| 8 | 8 | 0.05712 | 0.84× |
| 16 | 16 | 0.11425 | 1.69× |

At a single bank's nominal ten-clock issue interval, one serial engine can consume every word at eight bits, given a continuously available plane stream. At 16 bits one engine consumes only 62.5% of that rate. A local implementation also needs activation transposition or a plane-major buffer. The serial engine lacks W4 support and the 16 interleaved row slots of the parallel design. Test quality at reduced activation precision before trading the existing engine for serial replicas.

## Shift-EMA pair

`nf_shift_pair` accepts one x32 word containing adjacent signed states, two signed 9-bit writes and one common shift from 0 through 7. It registers both the old history and the updated pair. The update subtracts a rounded fraction of the old state before adding the new write. Halfway values round away from zero. Shift zero replaces the state. This follows [the EMA software reference](../../ema_model.py), whose adjacent channels share one shift.

A 256-channel block needs 128 state reads and 128 writes through a single x32 port. Even at one update pair per clock, state service alone requires at least 256 port cycles. The surrounding input quantizer, gate, history gain, addressing, reset sequencing and SRAM bitcells remain outside this cell. The module has no internal sequence memory.

## Reproduce

Use Python 3.12, Icarus Verilog 12.0, Yosys 0.52 with ABC, and OpenSTA 2.0.17. From the repository root, first run the software and RTL tests. The mapping stage uses the pinned public library in the [parent instructions](../README.md).

```sh
python -m unittest discover -s rtl/variants -v
bash rtl/variants/check.sh runs/variants-rtl
LIB=runs/lib/sky130_fd_sc_hd__tt_025C_1v80.lib bash rtl/variants/check.sh runs/variants-map
cat runs/variants-map/evidence.json
```

The independent Python scorer uses direct multiplication for serial test vectors and signed magnitude division for state updates. The gate models come from the Liberty truth tables. The mapping script excludes special isolation cells, checks the library hash and independently sums instance areas. Use a new build directory for each run.

For a local two-bit DelayNet checkpoint, the following command verifies the image round trip and emits size and SHA-256 receipts. The optional output is a new row-packed format, so use `transform(image, design, inverse=True)` before ordinary DelayNet replay.

```sh
python rtl/variants/pack_trits.py runs/pilot/trial-004.pt --write runs/pilot/trial-004.trit5
```
