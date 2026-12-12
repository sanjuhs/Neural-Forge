# Causal byte-hash ablation

This experiment adds one shared, trainable int4 lookup table to the [projected DelayNet](../DELAY.md) input. The search runner, baseline checkpoint format and previous measurements stay separate.

## Measured development BPC

| Updates | Shared rows | Seed 17 | Seed 23 | Mean | Reduction vs control |
|---:|---:|---:|---:|---:|---:|
| 400 | 0 | 2.10338 | 2.11204 | 2.10771 | — |
| 400 | 128 | 1.98804 | 1.98472 | 1.98638 | 0.12133 |
| 400 | 1,024 | 1.76617 | 1.76722 | 1.76669 | 0.34102 |
| 1,000 | 0 | 1.90836 | 1.90520 | 1.90678 | — |
| 1,000 | 128 | 1.79682 | 1.79902 | 1.79792 | 0.10886 |
| 1,000 | 1,024 | 1.61016 | 1.61378 | **1.61197** | 0.29481 |

The [400-update ledger](results/400/trials.jsonl) covers 819,200 scored training bytes per run and the [1,000-update ledger](results/1000/trials.jsonl) covers 2,048,000. Each budget started from scratch. All 12 images matched all 239,104 integer logits on the first development story. No final holdouts were evaluated.

Both seeds improved with both tables at each budget. At 1,000 updates the 128-row table reduced mean BPC by 5.7% within the same ROM bank count. The 1,024-row table reduced it by 15.5% with two extra banks. Both add parameters and extend the receptive field from 16 to 19 inputs. This experiment compares the entire feature addition. It does not isolate the effect of hashing from either change. These short CPU runs leave convergence at larger training budgets open.

## Comparison

Each restart uses the same untied width-64, depth-four int4 model, the same initial base weights, and the same training targets and real history across arms. A zero-filled table makes the initial logits identical. For every training crop, all arms include up to 18 preceding inputs, masking those targets. The base network needs 15 and a four-byte suffix needs three more. This is a fresh control because the earlier projected runs prepended only 15.

Training draws 16 crops of 128 targets per update from 4,096 pinned training stories. AdamW peaks at 0.004, warms up for 10% of the run and decays by cosine to 0.0004. Development scores include every byte of the same 192 stories at indices [6200, 6392), resetting state per story. Divide total bits by 149,864 Unicode code points for BPC or 149,912 UTF-8 bytes for BPB. Smaller is better.

## Integer inference and storage

At step t the model knows bytes through t and predicts byte t+1. It forms the last two, three and four bytes, skipping incomplete suffixes and excluding BOS. The newest byte occupies the low eight bits. For each suffix, XOR the unsigned word with its right shift by 11, then repeat with shifts of 7 and 9. XOR a length-specific constant and select the low address bits. Different suffixes can collide in the same row.

Each table row is a complete 64-channel vector. There is no projection. A signed int4 code in [−7, 7] has divisor 16. Add twice each selected code to the int8 embedding code with divisor 32, then clip once to [−127, 127]. The packed image holds the original DelayNet ROM followed by row-major nibbles, low nibble first. Code 8 is reserved. The row count is supplied separately.

| Shared rows | Extra table bytes | Total ROM bytes | ROM banks | SRAM banks | Estimated clocks per byte |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 57,664 | 4 | 1 | 49,763 |
| 128 | 4,096 | 61,760 | 4 | 1 | 50,080 |
| 1,024 | 32,768 | 90,432 | 6 | 1 | 50,080 |

The 128-row table fits unused capacity in four ROM banks under ideal packing. The larger table buys two more banks. At this width a single 4,096-row table would take **131,072 bytes**. Separate tables per suffix length would triple the table budget.

Both hash arms need up to three lookups and 192 extra scalar additions, with no extra MACs. SRAM remains at 2,368 bytes assuming 35 history and length bits plus a 576-bit vector accumulator in registers. These registers, the hash and address logic and the adders need physical area. There is no synthesis or timing result for this extension.

The cycle estimate leaves the base schedule unchanged. It charges one history update and three lookups at four hash clocks, eight serialized 32-bit reads at ten clocks each and sixteen four-lane add clocks per lookup. A final sixteen clocks handle clipping. This adds 317 estimated clocks per byte, about 0.64%. The estimate assumes no unmodeled contention.

## Run from the repository root

```sh
python stories.py --data data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest byte_hash.test_hash
python -m byte_hash.pilot --data data --out runs/hash-400
python -m byte_hash.pilot --data data --out runs/hash-1000 --steps 1000
```

Use a new output directory. Each run writes six packed binary images, a manifest with source and data hashes, and one JSONL row per trial including the packed image digest. The control uses the original DelayNet and its original streaming replay. The hash implementation decodes the packed nibbles and maintains a scalar rolling word for independent integer replay.
