# Fixed-point paged decoder

`decoder.cpp` scores or generates one token at a time using integer arithmetic throughout the model, cache, attention, output normalization, suffix copy and random draw. One self-contained ROM includes the model, constants, sampler and token-to-byte table. The C++20 program needs neither PyTorch nor the training data for generation.

Training and ROM preparation run off chip. The host uses the original half-precision coefficients to choose static integer constants. It computes logarithms, confidence intervals and BPC only after the decoder returns integer probability numerators. The dense NumPy implementation in `reference.py` is an independent causal arithmetic check. Its unrolled history and unpacked weights are for testing.

## Build and score development

Use a little-endian CPU, a C++20 compiler and the repository's Python requirements. Run these commands from the repository root. The trial directory supplies `plan.json`, `model.bin` and a matching `paged.json` from `night_select.py --mode paged`. Choose the data directory containing the corresponding tokenizer, decoder and split manifests.

```sh
mkdir -p runs/fixed
g++ -std=c++20 -O3 -march=native fixed/decoder.cpp -o runs/fixed/decoder
OMP_NUM_THREADS=1 python -m unittest fixed.test_fixed
OMP_NUM_THREADS=1 python -m fixed.study runs/B2 --data data/night \
  --exe runs/fixed/decoder --split dev --out runs/fixed/dev.json --rom runs/fixed/model.bin
runs/fixed/decoder --sample runs/fixed/model.bin 17 200
```

The last command starts from BOS with seed 17 and emits up to 200 tokens to stdout as raw decoded bytes. Token 0 stops generation. Truncation can leave a partial UTF-8 character. The generator consumes a fixed number of pseudorandom words per step and uses the same integer probability law as scoring.

For the [frozen pair](../results/overnight/), replace the trial with `results/overnight/primary` or `results/overnight/economy`. The published `fixed.bin` files are already complete. The training-time packed exports have a different format.

## Early development measurements

Each row scores all 40,676 BPE targets in 192 TinyStoriesV2-GPT4 development stories, totaling 149,864 Unicode code points. The regular score comes from the corresponding packed-model paged selection. Both use the same previously calibrated inverse temperature and suffix-copy policy. The plain column disables both. The schedule is analytical at 40 MHz with a full cache.

| Trial | Plain integer BPC | Selected integer BPC | Regular selected BPC | ROM bytes | SRAM bytes | Engines | Cycles per token |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.641488 | 0.637534 | 0.637538 | 1,168,137 | 23,552 | 2 | 318,820 |
| C0 | 0.636942 | 0.633462 | 0.633453 | 1,178,249 | 32,640 | 2 | 365,308 |
| B2 | 0.592827 | 0.590143 | 0.590128 | 1,169,673 | 30,464 | 3 | 395,307 |

The three examples had zero counted saturations and no targets whose output mass rounded to zero. B2 used a 176-token cache. On one 411-input development story, all 59,184 cache bytes, 841,728 logits and 1,233 probability numerators matched the integer reference through two wraps. The small signed BPC differences from the regular implementation reflect numerical changes. The 0.40 BPC target remains unmet in this comparison.

## Freeze and report

Freeze the exported ROM, executable, selection and source hashes before evaluating a held-out split. Use the same trial, data and executable. Replace `--rom` with `--frozen runs/fixed/model.bin`, set `--split canonical` or `--split fresh` and provide a new `--out` path for each. The runner requires byte-for-byte equality between the regenerated and frozen ROMs, checks the corpus manifest, and runs a synthetic cache-wrap parity test before opening the requested scoring file. It performs no calibration. No story from a held-out split enters that test.

Every story starts with an empty cache. All text targets, including the first after BOS, contribute exactly once. Padding and EOS are excluded. Each JSON report includes source-order per-story negative log likelihoods in nats and the number of targets, Unicode code points and UTF-8 bytes. The three arms are plain logits, fixed temperature, and the selected temperature with optional suffix copy. `night_final.summarize` computes ratios of aggregate sums, with paired percentile bootstrap intervals over stories. The held-out mode performs one streaming pass and does not rerank candidates. The development-only comparison reads the selected regular BPC from the saved decision.

## Integer arithmetic

The model supports a tied W4 embedding, W2 or W4 projections, KV dimension 16, width and feed-forward sizes divisible by 16, and vocabularies of 1,024, 2,048 or 4,096. Dimensions must also pass the memory and cycle checks. Quantities below use Qn to mean n fractional bits. Rounding uses nearest with ties towards positive infinity, except the integer square root and explicit floors.

* Each output row has a positive unsigned 16-bit coefficient. A single model-wide adjustment from 0 to 6 selects Q18 through Q12. W2 codes map to −3, −1, 1, 3 with the half factor folded into the row scale. W4 subtracts eight from each packed nibble. The exporter rejects overflow and zero scale after conversion.
* Residuals use signed 18-bit Q8 values in x32 words. RMSNorm computes the square sum in a wide integer, takes a bit-pair square root with epsilon 42,950 in Q32 and multiplies by a Q16 reciprocal and Q14 gain. The divider can cancel a factor of 16 from width and the shifted sum because every supported width is divisible by 16.
* Matrix inputs use signed int16 Q10, and dot products use int32. At most 2,048 columns times 32,768 times eight bounds the absolute sum by 2^29. Rotary phases use signed Q14 within a context and a second 32-page table. Pages repeat after 32 contexts. The cache stores two 16-element int8 vectors and two uint16 Q10 peaks per slot. Each decoded element is its signed code times its peak divided by 127 and 1,024.
* Attention scores use signed Q8 and approximate 1/127 by 129/16,384 for scaling QK. For exponentiation, a multiply by 47,274 approximates log2(e) in Q15. A 128-entry Q15 table and a shift evaluate powers of two at 1/128-octave resolution. Attention accumulates value codes times peaks times unnormalized masses. Each head uses a single truncated reciprocal and an exact remainder correction per channel. With at most 256 positions the biased numerator fits 46 bits and the reciprocal fits 25 bits. The reference uses direct integer division.
* Output logits use signed Q9, optionally rescaled by an unsigned Q8 inverse temperature. Each exponential has Q30 resolution and at least one unit of mass. Scaling by the floor of 2^52 divided by total mass assigns the residual ticks to the first maximum. This guarantees an exact sum of 2^52 and bounded sampling work. The suffix path branches on eight random bits and selects one of four tickets. The resulting mixture has denominator 2^62. Scores assume uniform bits. Generation uses a deterministic xoshiro128++ stream for reproducibility.

## Storage and timing

The 32-byte logical descriptor contains sixteen little-endian uint16 fields in this order.

```text
0x3146, width, heads, ff, depth, context, embedding bits, attention bits,
up bits, down bits, inverse temperature Q8, sqrt(width) Q11, copy enabled,
decoder bytes, vocabulary size, row-scale adjustment
```

Packed matrices and their row scales follow, then norm gains, local phases, page phases, the 256-byte exponential table, a 32-byte policy and the token decoder. The regular model's 16-bit storage slots now hold fixed integers. Constants and row ordering are part of the ROM format.

For B2, the 25,344-byte KV ring, 256-byte suffix history, 256-byte SRAM copy of the exponential table and 4,608-byte shared workspace total 30,464 bytes. The workspace is reused for attention, feed-forward computation and the complete vocabulary score buffer. Counters, query registers, accumulators, phase words, row staging and PRNG state consume logic outside these memories. The host's scoring records, trace buffers and file I/O are separate from decoder state.

`cost.py` starts from the [matrix and memory schedule](../night_cost.py). It charges serial normalization, rotary and KV conversion, guarded residuals, score scaling, reciprocal correction, two complete vocabulary mass scans and suffix copy. A tile of up to four query heads reads each K and V vector once. This saves 84,480 SRAM clocks on B2. The score buffer is written and read once. The former probability-buffer traffic pays for the exponential LUT read. The estimate assumes a single SRAM port, eight 16 × 8 attention multipliers, a pipelined 32 × 18 helper, a serial divider, an integer square root unit, and 64 wide accumulation registers for the four-head tile. It excludes startup, output backpressure and unplanned stalls.

These are architectural screens. Logic area, routing, timing, boot latency and power remain unverified. In particular, 395,307 clocks against a 400,000-clock target leaves little margin. No transistor, energy or fabricated-chip measurement is implied.

## Export bank contents and verify readback

```sh
python -m fixed.banks runs/fixed/model.bin --out runs/fixed/banks --hex
python -m fixed.banks --verify --out runs/fixed/banks --recover runs/fixed/readback.bin
cmp runs/fixed/model.bin runs/fixed/readback.bin
```

By default the exporter selects the fewest engines that meet the nominal cycle budget. To reproduce either frozen manifest, use `--engines 3 --hex` on export. Verification takes the engine count from the manifest. The smaller D82w108 model needs three engines to cover the added stall allowance. The bank contents are unchanged by the issue schedule.

The exporter uses the [x32 slab layout](../ROM.md) for the packed integer matrices and replays each matrix word against actual bank files. Matrix storage comes first, followed by norms and local phases. The 32-byte descriptor moves here so the matrix read trace starts at word zero. The remaining logical sections follow unchanged. The manifest records offsets, hashes, word counts and the minimum bank issue interval. For B2 the 286,400 matrix words had a minimum same-bank interval of 24 clocks, exceeding the ten-clock requirement. This replay covers matrix ROM requests only. All other cycle costs are estimates. Verification reconstructs the original logical ROM byte for byte. Supply a previously trusted digest with `--manifest-sha256` to authenticate the manifest itself.

For a faster CPU run, pass `--workers 2` to `fixed.study`. Each worker scores a contiguous group of complete stories from cold starts. Their integer probability numerators are joined in source order before the host computes losses. This parallelism only changes evaluation on the host. One chip still emits one stream.
