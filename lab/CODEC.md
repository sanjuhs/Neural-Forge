# From probability to a lossless file

The development comparison uses actual arithmetic-coded bytes. The [host codec](codec.cpp) losslessly encodes and decodes the integer models' BPE token sequences. The decoder needs the shared frozen model and the archive. It never sees a reference token or a future prediction.

## Results on the fixed development set

The input covers all 192 trimmed TinyStoriesV2-GPT4 development stories, totaling 40,676 text tokens, 149,864 Unicode code points and 149,912 UTF-8 bytes. Each story starts with BOS and an empty prediction state. There is no EOS target. Both models recovered identical framed token data and identical story bytes.

| Model | Ideal BPC | Payload bytes | Payload BPC | Framing bytes | Archive bytes | Archive BPC |
|---|---:|---:|---:|---:|---:|---:|
| D82 | 0.544922 | 10,209 | 0.544974 | 416 | 10,625 | 0.567181 |
| D82w108 | 0.549438 | 10,293 | 0.549458 | 416 | 10,709 | 0.571665 |

* D82 used 81,666 bits through arithmetic termination and six final padding bits. D82w108 used 82,342 bits plus two padding bits. Their arithmetic payloads were within two bits of the respective ideal log losses before byte padding.
* The model score excludes framing. A real archive must also represent story boundaries to reset the model. With fixed 16-bit lengths for these stories and a 32-byte header and footer combined, this implementation adds 0.022207 BPC for that purpose and for integrity checks.
* This accounting assumes both sides already possess the model image. A stand-alone transfer of the model as well would add over a megabyte. The original delimiter text and stripped whitespace are outside the benchmark.

## Reproduce from the repository root

Use a little-endian host, Python 3.12 and a C++20 compiler supporting unsigned 128-bit arithmetic. The [preparation instructions](../results/overnight/REPRODUCE.md) create `data/night/dev.jsonl`. Pick a fresh output directory.

```sh
mkdir -p runs/codec
g++ -std=c++20 -O3 -march=native fixed/decoder.cpp -o runs/codec/reference
g++ -std=c++20 -O3 -march=native -DNF_CODEC_FSM -DNF_CODEC_FASTSTATE lab/codec.cpp -o runs/codec/codec
python -m unittest -q lab.test_codec
for model in primary economy; do
  python -m lab.test_codec --report --rom "results/overnight/$model/fixed.bin" \
    --stories data/night/dev.jsonl --codec runs/codec/codec \
    --decoder runs/codec/reference --out "runs/codec/$model"
done
```

The driver writes `report.json`, the archive `stories.nfc`, raw and recovered token files, and mass comparisons in each output directory. For each model the driver starts a separate reference process using [the fixed decoder](../fixed/decoder.cpp). It compares every selected probability numerator against the encoder's and decoder's outputs. The table uses the same Q8 inverse temperature and suffix-copy policy as the fixed model. The driver compares input and decoded token streams byte for byte and reconstructs the original trimmed UTF-8 strings using the ROM's byte decoder. It also checks the byte and Unicode counts in each source record. Published hashes are SHA-256. A compiler change can alter executable hashes while preserving the model, mass stream and archive.

### Lower-level interface

```sh
model=results/overnight/primary/fixed.bin
runs/codec/codec encode "$model" runs/codec/primary/tokens.bin runs/codec/example.nfc
runs/codec/codec decode "$model" runs/codec/example.nfc runs/codec/check.bin
cmp runs/codec/check.bin runs/codec/primary/tokens.bin
```

The input follows `fixed.study`. Each record has a little-endian uint32 length followed by that many little-endian uint16 IDs. The count includes BOS (0), followed by 1 to 999,999 nonzero text IDs. The optional `--masses FILE` flag writes one little-endian uint64 selected numerator per target in source order.

### Optional causal corrections

Add `--fsm FILE` to both encode and decode, or replace `--decoder runs/codec/reference` with `--fsm FILE` in the Python command. Corrections see visible input tokens and change raw Q9 logits before temperature scaling, saturating at the signed 16-bit bounds. Choose one image.

| Predictor | Build flag | Image |
|---|---|---|
| P4 count residual | `-DNF_CODEC_FSM` | 4,096 bytes from [Counts.pack](models.py). The first 2,048 signed bytes are Q7 biases and the remaining 2,048 are Q7 slopes. |
| Learned FSM | `-DNF_CODEC_FSM` | [NFS1](fsm.hpp) with the backbone vocabulary |
| Recency and frequency or suffix state | `-DNF_CODEC_FASTSTATE` | [FST1](faststate.hpp) with the backbone vocabulary and attention window |

P4 increments the current ID's counter on each visible input, including BOS. It resets per story and caps counts at 255. For a candidate with count `n` the Q9 logit receives `4 × (bias + slope × floor(log2(n+1)))`. This needs a 2,048-byte counter array in addition to the backbone. The table specifies image formats only. Recheck whole-device memory and clocks for every pairing.

In corrected mode the encoder and decoder check each other's mass stream. The ordinary D82 reference lacks these corrections, so `matching_fixed_masses` is null. A six-bit KV-cache build needs `-DNF_KV6` on both executables and uses a distinct file signature. The [stream probe](probe.cpp) can use the same feature flags for probability comparisons without the arithmetic coder.

## Probability and coding details

1. The codec calls the fixed decoder's public `forward` method and captures raw Q9 logits through its trace stream. It reconstructs the calibrated distribution using the ROM's integer inverse temperature and exponential lookup table. The first maximum receives the remainder after scaling positive output masses to exactly 2^52 ticks.
2. The suffix policy mixes up to four tickets into that distribution. For base numerator `b`, Q8 mix `m` and `h` ticket hits, the selected numerator is `4 × (256 − m) × b + m × h × 2^52`. The total across the whole vocabulary, including BOS, must equal 2^62. Encoding text targets never renormalizes away BOS.
3. The binary arithmetic coder maintains inclusive 64-bit bounds. A common leading bit is emitted immediately. The middle-half case defers the next complementary bit to avoid interval collapse. Normalization leaves more than 2^62 points before every symbol, so even a one-tick mass has a nonempty subinterval. Updating the bounds and inverting the decoder position use unsigned 128-bit intermediates. Only the diagnostic log-loss calculation uses floating point.
4. A single arithmetic stream spans the corpus. The prediction state resets at every story while arithmetic state continues. The decoder consumes the recorded number of symbols and implicitly zero-extends its final lookahead. Payload bits include the final termination bits. Payload bytes include zero padding to the next byte.

The frame begins with `NFC1` for the eight-bit cache or `NFK1` for the six-bit cache, then 64-bit FNV-1a fingerprints of the neural model and optional FSM image (zero if absent), the uint32 story count and one uint16 record length per story. A zero length escapes to an additional uint32. All integers use little-endian order. The arithmetic payload is followed by a 64-bit FNV-1a checksum of all preceding bytes. The fingerprints help detect accidental corruption and model mismatches. This research format is intended for trusted files.

This host validation uses a cumulative distribution array and a wide-integer arithmetic coder outside the inference hardware. It establishes achieved compression on the fixed text protocol. A chip implementing the coder would need a separate design and additional resource accounting.
