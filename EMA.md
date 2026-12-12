# Shift-EMA and hybrid decoders

The pure control replaces every attention layer with a bank of leaky accumulators. The hybrid inserts selected multi-query attention layers between accumulators. Both use the same 2,048-piece BPE vocabulary, tied input and output table, and an independent binary16 readout bias. The comparison asks whether a compact history can save SRAM while preserving next-token quality.

## Run a matched comparison

Use the prepared V2-GPT4 corpus and the PyTorch environment from the overnight search. These commands assume a GPU already exists. They never provision one. Add `--device cpu` to the training command for a CPU check. Choose a fresh output folder for each new training job.

```sh
python night_train.py --family ema --stories --config '{}' \
    --steps 5000 --data data --out runs/ema
python night_train.py --family ema --stories --config '{"ff":576,"attention":[1,3]}' \
    --steps 5000 --data data --out runs/hybrid

OMP_NUM_THREADS=3 python ema_score.py runs/ema --data data --adapt
OMP_NUM_THREADS=3 python ema_score.py runs/hybrid --data data --adapt
python -m unittest test_ema
```

The data directory for scoring needs the serialized development rows and decoder. With `--adapt`, it also needs the validation text, tokenizer and manifest. Alternatively supply `--calibration path.json`, a JSON array produced by `night_adapt.calibration_docs`. Calibration uses 96 separate stories beginning at nonempty validation index 6,500. The scoring command records a frozen policy in `ema_policy.json` and its 32-byte copy table in `ema_policy.bin`. The model ROM, decoder, optional table and optional inverse-temperature word are separate payloads.

After selection, use `--policy runs/hybrid/ema_policy.json --split fresh` or `--split canonical` on the frozen candidate. Omit `--adapt` for holdouts. Select raw, calibrated or calibrated with copy before opening those splits. The scorer records the comparative scores together for auditing. Training never accesses the holdouts.

## Architecture

For each EMA layer, RMS-normalize the input and project it to a write vector and a content gate. Eight equal channel groups use fixed shifts from zero to seven. Each group reads its previous state **before** updating. A zero shift gives an exact one-token delay. For each channel the deployed update is

```text
write = clip(round_even(32 * value), -255, 255)
history = state * 2^(-5 - ceil(k / 2))
leak = sign(state) * ((abs(state) + floor(2^k / 2)) >> k)
state = state - leak + write
selected = history * (1 + clip(gate, -1, 1))
```

The leak rounds ties away from zero and therefore treats opposite signs symmetrically. A magnitude bound of 255 × 2^k holds by induction from a cold start. At either bound the leakage has magnitude 255, and the update before adding the write is monotone. The largest possible magnitude is 32,640, within signed 16 bits. The reference uses wide integer intermediates for safety. The state update requires shifts and addition or subtraction. The content gate, projections and normalization still require arithmetic beyond shifts.

A learned output projection maps the gated history into the residual stream. A second pre-normalized residual path uses an up projection, ReLU and signed down projection. The gate and down projection let the model control the sign of residual updates. A feed-forward branch cannot by itself guarantee zero drift.

Attention indices are zero based. An attention layer replaces one EMA layer. It uses a signed 8-bit key and value with separate binary16 scales per position, the same local window as the training context, and 32 additional binary16 rotary pages. It evicts the oldest slot after wrap. The EMA layers retain their histories for the whole story. All layers start cold for each new story.

## What is measured

The training path vectorizes eight causal filters using one batched matrix product per EMA layer. At full QAT the input writes use the same quantizer as inference. The filter uses real-valued decay and omits the intermediate leakage rounding, so its gradient can propagate through time in parallel. A training step has a bounded context. The quick score in `curve.jsonl` resets on each context boundary.

For a promoted image, `ema_score.py` unpacks the saved bytes once and scores each unbroken story, including the first target after BOS. It excludes BOS and padding from the denominator. The development report in `dev.json` contains the following fields.

| Field | Meaning |
|---|---|
| `bpc`, `bpb` | Raw signed-shift BPC and BPB from total nats divided by log(2) and the corpus character or byte count |
| `surrogate_bpc` | Same packed parameters, full stories and unrounded temporal leakage |
| `shift_delta_bpc` | Raw BPC minus surrogate BPC, isolating the leakage change |
| `stream` | A first-story token-by-token reference compared with parallel scoring using high precision projection arithmetic |
| `calibrated_bpc`, `copy_bpc` | Optional independent temperature calibration and causal suffix-copy mixture |

The packed image includes matrix fields, binary16 per-row scales, normalization parameters, readout bias and any rotary tables. Two-bit weights have four levels, not ternary codes. The deploy scorer implements the signed integer recurrence and quantized key/value storage. Projection accumulation, gate arithmetic, normalization and softmax use floating point. The stream comparison checks numerical agreement in software. A complete integer datapath, synthesized area, routed timing and energy remain open.

## SKY130 exploration budget

The table uses the 12,489-byte decoder, four bytes for inverse temperature, the optional 32-byte mixture table, and 256 bytes of suffix history. Scheduled cycles include the conversion allowance from the integer projection study. The reference configuration for all four rows has width 256, context 128, eight heads of dimension 16 and a four-bit embedding.

| Body | Depth | FF width | Attention layers | ROM / SRAM banks | Engines | Estimated clocks per token |
|---|---:|---:|---|---|---:|---:|
| W4 | 4 | 448 | none | 71 / 2 | 1 | 391,798 |
| W4 | 4 | 576 | 1, 3 | 72 / 4 | 2 | 283,960 |
| W2 | 6 | 672 | none | 69 / 2 | 2 | 303,122 |
| W2 | 6 | 768 | 1, 3, 5 | 68 / 5 | 2 | 347,525 |

The scheduler estimates one generated BPE token at a full cache. It models x32 ROM striping with ten clocks between issues to a bank, a single SRAM port, 32-row slabs and no overlap of memory phases. It allocates six clocks per EMA channel plus five 16-bit transfers and charges all projections, readout, table lookup, normalization, any attention, and sampler control. SRAM assumes reusable 16-bit workspaces with accumulator registers outside SRAM. The 400,000-cycle target assumes a 40 MHz clock. `ema_cost.json` reports all engine counts and memory profiles. A model that passes this analytical screen still needs hardware verification.
