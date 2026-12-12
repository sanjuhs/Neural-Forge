# Quantized projection engine

`nf_projection` accepts a packed 32-bit ROM word and signed 16-bit input lanes each valid cycle. It issues a completed row five rising edges after the last input word. There is no output backpressure. Two engines can alternate rows of a 32-row slab, as assumed in the two-engine estimate in [night_cost.py](../night_cost.py).

## Word and result contract

| Mode | Input lanes | Field value for code c | Multiplier applied **after** the integer accumulator |
|---|---:|---|---|
| W2 | 16 | 2c − 3 | row scale × input scale / 2 |
| W4 | 8 | c − 8 | row scale × input scale |

Lane zero occupies the least significant bits. In W4 mode the upper 128 activation bits are ignored. W4 splits each nibble into two 2-bit selectors and computes `4 × (high − 2) + low`. Both modes share the reduction tree. Each engine keeps 16 independent signed 32-bit running sums. A synchronous reset flushes the valid pipeline. Assert `first_word` on the first word of a row, hold the precision constant for that slot and assert `last_word` on the final word. A single-word row asserts both. For short tails, zero-pad unused activation lanes. Keep the maximum absolute **partial** sum below 2³¹. At 1,024 columns the worst W4 bound is 268,435,456.

The RTL stops at the integer sum. The ordinary host reference uses floating-point activations. The integer evaluation below measures the separate effect of input quantization on language quality. Also outside this block are physical ROM and SRAM, banking and scheduling, scale application, sampling, normalization, attention and I/O.

## Verification and mapping

The [reference receipt](evidence.json) covers one isolated engine. Icarus 12.0 replayed **7,519 clocks and 802 completed rows** against an independent Python signed-integer oracle at both RTL and mapped gate level. Stimuli include signed endpoints, every code, reset with in-flight work, bubbles, consecutive updates to one slot, interleaved rows and mixed modes. The zero-delay gate simulation uses cells generated from the same Liberty truth tables.

Yosys 0.52 with ABC mapped **7,351 standard cells** totaling **0.067631 mm²** of cell area, including 0.030239 mm² of sequential cells. The receipt generator independently sums the Liberty areas of the instantiated cells. Two copies would consume about 0.135262 mm² before placement overhead or shared logic.

OpenSTA 2.0.17 reported +14.9641 ns setup slack and +0.3156 ns hold slack at the typical 1.80 V, 25 °C corner. The isolated timing model uses a 25 ns ideal clock, 2 ns port delays, 150 ps input transitions and 10 fF output loads. Wire parasitics, clock skew, other corners and integration effects remain unmeasured.

### Reproduce from the repository root

Use Python 3.12 and Icarus Verilog for the first command. Full mapping additionally needs Yosys with ABC, OpenSTA (`sta`), Bash, curl and sha256sum. Use a fresh build directory for each check.

```sh
bash rtl/check.sh runs/rtl-only
mkdir -p runs/lib
lib=sky130_fd_sc_hd__tt_025C_1v80.lib
rev=26f18dd9805d73d3cf9a69052d34e8f5e834a467
curl -fLsS "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$rev/flow/platforms/sky130hd/lib/$lib" -o "runs/lib/$lib"
LIB="runs/lib/$lib" bash rtl/check.sh runs/rtl-mapped
cat runs/rtl-mapped/evidence.json
```

The script checks the library hash, excludes special low-power isolation cells from mapping and writes the resulting Verilog, timing reports and vector logs into the specified directory. Tool revisions may change the mapped netlist.

### Replay a packed candidate

Pass a trial directory containing `plan.json` and `model.bin` from the night search. This optional check needs PyTorch and Icarus.

```sh
python rtl/image_check.py runs/trial runs/image-replay --all
```

This reorders each packed matrix into 16-row slabs, feeds one deterministic int16 input vector per matrix and checks all raw signed sums against the PyTorch unpacker. Removing `--all` checks the first 16 rows of each matrix. W8 and unsupported model formats are excluded. The receipt records the image SHA-256 and verified row count. An initialization-only test with the default student exercised 10,528 rows over 252,423 clocks. These clocks count the arithmetic stimulus alone.

### Replay activations from a language-model pass

Use a trial containing its frozen paged sampler or substitute `selection.json` for the BOS-retaining policy. Omit `--selection` and use `--anchor` to measure the BOS-retaining model without copy or calibration.

```sh
python night_integer.py runs/trial --data data/night --selection runs/trial/paged.json \
  --out runs/arithmetic.json --vectors runs/activations.pt
python rtl/image_check.py runs/trial runs/trace-replay --all --vectors runs/activations.pt
```

The arithmetic comparison scores every development target with the same sampler and reports three variants.

- **baseline** uses the normal packed weights and int8 KV cache.
- **int16** converts every input to a learned projection, including the tied readout. One FP32 scale per vector is the peak absolute value divided by 32,767, with a unit scale for the zero vector. Codes round to nearest even. The reference widens both operands to signed int32 for the dot product, then applies the row and activation scales in FP32. W2 has an extra factor of ½.
- **int16_fp16_sram** additionally rounds stored residuals, normalized inputs, rotated queries, attention scores, probabilities, attention outputs and ReLU outputs to binary16. RMS normalization, attention arithmetic, softmax and output rescaling still use floating point. KV storage stays int8 with binary16 scales.

The trace selects the first development story long enough to reach the first context wrap. It captures that input position's real projection operands from the third variant. The RTL check compares raw sums with both the direct integer results and an independent packed-weight decode. It validates one position per replay. The full-corpus BPC scores come from software.

The report charges serial conversion cycles on top of the standard estimate. It assumes two reads and one write per activation pair in existing scratch storage, two compute passes per vector, 32 clocks per reciprocal and one additional scaling cycle per row. A schedule that met its target without these costs can require another engine.
