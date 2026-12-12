# Neural Forge

Explore how much text prediction quality fits into a small SKY130 inference design. The first experiment trains byte predictors, keeps the designs with the best trade-offs between bits per character, ROM and SRAM, and mutates those designs. Training runs on a host CPU or GPU. The chip budget applies to inference.

[Overnight campaign](OVERNIGHT.md) · [Design notes](RESEARCH_NOTES.md) · [Revised byte model](DELAY.md) · [Hardware](rtl/README.md) · [Floorplan](physical/README.md)

## First experiment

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

## Reproduce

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

## Scoring contract

The [public dataset](https://huggingface.co/datasets/roneneldan/TinyStories) loader verifies the first 10,000,000 bytes of each original V2-GPT4 file at a pinned revision. It selects 4,096 complete training records and validation records [6200, 6392), zero-based, trimmed after delimiter splitting. The development slice contains 149,912 UTF-8 bytes and 149,864 Unicode code points.

For every story, reset the delay buffers, feed a beginning symbol and score all bytes once. Exclude padding and any end marker. Sum negative log likelihood in bits over the corpus. Divide by the number of Unicode code points for BPC or by UTF-8 bytes for BPB. The runner uses the development slice for selection. It never scores final holdouts. This short-context byte experiment has no direct per-token speed comparison with a subword model.

## Inference contract and limits

Each layer mixes the current vector and one delayed vector, applies a leaky rectifier with a quarter slope, adds the residual and rounds to signed eight-bit values with ties to even. Training uses floating-point gradients and straight-through rounding. The ternary mixer stores two bits per weight and supports add, subtract or skip. Four-bit mixers use signed codes from −7 to 7. Embeddings and readout remain int8. The packed format stores embedding rows, layer rows with low fields first, then readout rows. Design parameters are supplied separately. The streaming CPU reference checks integer logits before the host softmax.

```sh
python budget.py --rom-bytes 262400 --sram-bytes 6400
```

The exploratory profile reserves at most 72 × 16 KiB ROM banks, 8 × 4 KiB SRAM banks and 5.65 mm² of macro outlines in a 10 mm² user region. These are project limits. The screen assumes ideal packing. SRAM includes the delay rings, two byte vectors, an int32 scratch vector and 256 int32 logits. The count excludes sampling, control and I/O. An optional whole-token cycle count can be tested against 400,000 cycles at 40 MHz. Unknown timing stays null. This model predicts one byte per token.

Before promoting a candidate, measure the complete schedule including the head, render the integer datapath in RTL, check bit parity and measure mapped logic, placement, timing and power. No physical feasibility or energy savings have been established.
