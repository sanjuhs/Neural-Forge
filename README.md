# Neural Forge

[Illustrated experiment archive](site/) · 12 guides, 432 individual records and an offline edition.

**The latest SKY130-screened decoder scored 0.538237 bits per character on 2,000 held-out TinyStories and 0.541836 on another 1,000.** It combines a five-layer low-bit network with a 384-token history and a learned confidence gate. On the same text it reduced loss by 4.51% and 4.59% against D82. The 0.40 target remains open.

[Results and hardware trade-offs](results/diversity/) · [All ten predictor families](results/diversity/EXPERIMENTS.md) · [Reproduce or sample](lab/) · [Checkpoints](results/diversity/checkpoints/) · [Offline dashboard](https://github.com/sanjuhs/Neural-Forge/raw/refs/heads/main/results/diversity/dashboard.html)

| Model | Dev BPC | Test BPC | Confirmation BPC | SRAM banks | Engines |
|---|---:|---:|---:|---:|---:|
| Primary | 0.519798 | 0.538237 | 0.541836 | 8 | 4 |
| Economy | 0.521560 | 0.539797 | 0.543202 | 6 | 3 |
| D82 control | 0.544922 | 0.563638 | 0.567892 | 8 | 3 |

The additional campaign ran 139 GPU training jobs and cost $15.76. All eight pods were terminated. Both hybrid images passed software replay and isolated [confidence controller](lab/gatertl/) RTL checks. The memory footprint and cycle budgets are estimates pending full-chip integration.

## Earlier D82 campaign

**How much language modeling fits in a 10 mm² SKY130 design?** The previous integer decoder, D82, scored **0.561879 bits per character** on 5,000 held-out TinyStoriesV2-GPT4 stories and **0.563378** on a second 1,000. The 0.40 target remains open. We trained 93 runs on four RTX 4090s, screened 197 designs and verified 156 integer variants. The RunPod campaign spent **$15.85 of $20**. All four pods were terminated.

[Research report](results/overnight/README.md) · [Reproduce the results](results/overnight/REPRODUCE.md) · [Download the dashboard](https://github.com/sanjuhs/Neural-Forge/raw/refs/heads/main/results/overnight/dashboard.html) · [Trainable weights](results/overnight/primary/weights.pt) · [SKY130 engine](physical/engine/README.md)

| Frozen design | Canonical BPC ↓ | Fresh BPC ↓ | ROM bytes | SRAM bytes | SRAM banks | Estimated clocks/token with stalls |
|---|---:|---:|---:|---:|---:|---:|
| [D82](results/overnight/primary/) · quality | **0.561879** | **0.563378** | 1,171,401 | 30,976 | 8 | 391,318 |
| [D82w108](results/overnight/economy/) · smaller cache | 0.565989 | 0.567538 | 1,170,249 | 24,496 | 6 | 357,298 |

Both use five multi-query attention layers with 2-bit feed-forward matrices and a tied 4-bit token table. Shortening the attention window from 144 to 108 tokens saves two SRAM banks and 34,020 modeled clocks per token for an extra 0.004110 BPC on the canonical set. Three projection engines are assumed for both. We froze both designs before opening the holdout scores. BPC divides total predictive loss in bits by original Unicode code points. Each story starts with a cold cache.

![D82 token path, ROM allocation and SRAM comparison](results/overnight/architecture.svg)

### Generate a D82 sample

A little-endian host and a C++20 compiler are sufficient. The command generates up to 200 tokens with seed 17. The [unedited sample](results/overnight/primary/seed17.txt) illustrates the model's limited long-range coherence.

```sh
mkdir -p runs
g++ -std=c++20 -O3 -march=native fixed/decoder.cpp -o runs/decoder
runs/decoder --sample results/overnight/primary/fixed.bin 17 200
```

Open the downloaded `dashboard.html` locally to compare SRAM, ROM, development loss and cycle estimates. The default schedule includes a stall allowance. The [holdout report](results/overnight/README.md) includes paired uncertainty estimates and the limitations of the search.

### D82 hardware evidence

The GPU trains the models. The [integer software decoder](fixed/README.md) covers inference from BOS through sampling. Both ROM images survived bank export and readback, and the [projection RTL](fixed/VECTORS.md) matched 11,328 row sums per model at the first cache overwrite. Sharing an activation across 16 rows reduced estimated energy per word by 7.63% on one D82 trace of a placed engine. Full-chip energy remains unknown.

**Physical feasibility is open.** The 40 MHz schedule assumes a custom 16 KiB ROM. Its planned outline has only 0.54% area headroom for D82 under the memory cap. Memory pin access, integrated routing, timing extraction and signoff remain. The next hardware experiment is a real ROM macro and one routed controller-to-engine tile, starting with D82w108 for the extra area and timing margin.

[Overnight search design](OVERNIGHT.md) · [Neon review and follow-ups](RESEARCH_NOTES.md) · [Revised byte model](DELAY.md) · [Hardware](rtl/README.md) · [Floorplan](physical/README.md)

## Earlier CPU byte pilot

[Six CPU trials](results/cpu-pilot/trials.jsonl) on TinyStoriesV2-GPT4, 400 updates and 819,200 scored training bytes per trial, seed 17. Lower is better. ROM is packed parameter storage. SRAM is estimated working storage.

| Trial | Parent | Width × layers | Mixer | Delays | BPC | BPB | ROM bytes | SRAM bytes |
|---|---|---|---|---|---:|---:|---:|---:|
| 000 | seed | 64 × 4 | ternary | doubling | 2.58625 | 2.58542 | 41,024 | 2,368 |
| 001 | seed | 64 × 4 | int4 | doubling | 2.25434 | 2.25362 | 49,216 | 2,368 |
| 002 | 001 | 64 × 5 | int4 | doubling | 2.23655 | 2.23583 | 53,312 | 3,392 |
| 003 | 000 | 128 × 4 | ternary | doubling | 2.10100 | 2.10032 | 98,432 | 3,712 |
| 004 | 003 | 256 × 4 | ternary | doubling | **1.87712** | **1.87652** | 262,400 | 6,400 |
| 005 | 002 | 64 × 5 | int4 | unit | 2.10791 | 2.10724 | 53,312 | 1,728 |

At identical width and depth, shortening the five delays from 1, 2, 4, 8, 16 to 1 each saved 1,664 bytes and improved development BPC by 0.129 in trials 002 and 005. Both still need one whole SRAM bank. Repeat with more seeds and longer training before choosing a schedule. Trial 004 had the best quality and the highest storage cost. Its integer replay matched all 239,104 logits on the first development story. The **0.40 BPC** stretch target is open.

### Reproduce

Use Python 3.12 with PyTorch 2.8 or later. For GPU runs, install the matching CUDA build of PyTorch and add `--device cuda` to the training command. The example ran with PyTorch 2.8.0+cpu. Run directories must be new.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python stories.py --data data
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python forge.py --legacy --out runs/pilot --steps 400 --rounds 3 --children 2
python replay.py runs/pilot/trial-004.pt --write runs/pilot/trial-004.bin
```

Training is offline after preparation. Each generation selects the nondominated designs on BPC, ROM bytes and SRAM bytes, then proposes unseen one-change children in round-robin order. The first generation has two precision controls. Children train from scratch on matching sampled windows. The cap is two controls plus `(rounds - 1) × children` trials. Seeds govern both minibatches and mutations. Numerical differences across machines can change which designs get expanded.

The output includes a [manifest](results/cpu-pilot/manifest.json) with source and split hashes, a JSONL ledger with parents, a checkpoint per trial and a [Pareto frontier](results/cpu-pilot/frontier.json). Training seconds exclude evaluation and export. A bounded search is not a spending limit. No command provisions a GPU. On an already configured runner, `python check_runpod.py` makes a read-only pod-list request using the environment variable `RUNPOD_API_KEY`. Keep credentials outside this repository.

### Scoring contract

The [public dataset](https://huggingface.co/datasets/roneneldan/TinyStories) loader verifies the first 10,000,000 bytes of each original V2-GPT4 file at a pinned revision. It selects 4,096 complete training records and validation records [6200, 6392), zero-based, trimmed after delimiter splitting. The development slice contains 149,912 UTF-8 bytes and 149,864 Unicode code points.

For every story, reset the delay buffers, feed a beginning symbol and score all bytes once. Exclude padding and any end marker. Sum negative log likelihood in bits over the corpus. Divide by the number of Unicode code points for BPC or by UTF-8 bytes for BPB. The runner uses the development slice for selection. It never scores final holdouts. This short-context byte experiment has no direct per-token speed comparison with a subword model.

### Inference contract and limits

Each layer mixes the current vector and one delayed vector, applies a leaky rectifier with a quarter slope, adds the residual and rounds to signed eight-bit values with ties to even. Training uses floating-point gradients and straight-through rounding. The ternary mixer stores two bits per weight and supports add, subtract or skip. Four-bit mixers use signed codes from −7 to 7. Embeddings and readout remain int8. The packed format stores embedding rows, layer rows with low fields first, then readout rows. Design parameters are supplied separately. The streaming CPU reference checks integer logits before the host softmax.

```sh
python budget.py --rom-bytes 262400 --sram-bytes 6400
```

The exploratory profile reserves at most 72 × 16 KiB ROM banks, 8 × 4 KiB SRAM banks and 5.65 mm² of macro outlines in a 10 mm² user region. These are project limits. The screen assumes ideal packing. SRAM includes the delay rings, two byte vectors, an int32 scratch vector and 256 int32 logits. The count excludes sampling, control and I/O. An optional whole-token cycle count can be tested against 400,000 cycles at 40 MHz. Unknown timing stays null. This model predicts one byte per token.

Before promoting a candidate, measure the complete schedule including the head, render the integer datapath in RTL, check bit parity and measure mapped logic, placement, timing and power. The CPU byte pilot did not establish physical feasibility or energy savings.
