# TinyStoriesV2-GPT4 architecture search

**D82 reached 0.561879 bits per Unicode character on the 5,000-story holdout.** The smaller D82w108 uses the same trained weights and saves two SRAM banks for 0.004110 extra BPC. Both fit the project's analytical SKY130 screen. The 0.40 target is still open.

[Reproduce the results](REPRODUCE.md) · [Download the interactive dashboard](https://github.com/sanjuhs/Neural-Forge/raw/refs/heads/main/results/overnight/dashboard.html) · [Decision recorded before testing](freeze.json) · [Development table](dev.csv) · [Full ledger](ledger.jsonl)

## Frozen scores

Lower BPC is better. The selected integer probabilities include temperature adjustment and a bounded same-story suffix-copy option. The last column is the change from the 144-token design to the 108-token design. Intervals use 10,000 paired whole-story resamples.

| Evaluation | D82 | D82w108 | Extra BPC with the smaller window, 95% interval |
|---|---:|---:|---:|
| [Selection](freeze.json) · 192 stories | 0.544922 | 0.549438 | +0.004516 |
| [Canonical](canonical_pair.json) · 5,000 stories | **[0.561879](primary/canonical.json)** | [0.565989](economy/canonical.json) | +0.004110 [0.003900, 0.004322] |
| [Fresh](fresh_pair.json) · 1,000 stories | **[0.563378](primary/fresh.json)** | [0.567538](economy/fresh.json) | +0.004160 [0.003681, 0.004655] |

The primary 5,000-story estimate has a 95% bootstrap interval of 0.557480–0.566459 BPC. Its plain integer score was 0.562963 before applying the calibrated policy. The corresponding selected score per UTF-8 byte was 0.561654. Across both models and both holdouts the decoder counted 0 clipping events and 0 targets with a zero mass before flooring.

The [decision rule](../../OVERNIGHT.md#final-decision-rule) was committed before the [frozen ranking and ROMs](https://github.com/sanjuhs/Neural-Forge/commit/f4e63487db362560813befe972089b8a2986ae1a). We selected the best eligible integer development score and the smallest memory-plus-engine outline within 0.005 BPC. Each frozen image scored every holdout story once with an empty initial cache. The holdouts are disjoint slices of the same TinyStories validation corpus. The intervals describe story variation only. They omit variation across training seeds and give no evidence about other text domains.

Each score sums the negative log probabilities of the original text tokens in bits, then divides by the number of Unicode code points after trimming. BOS starts each story. Padding and terminal markers are excluded. The canonical set has 3,950,544 characters and the fresh set has 793,258. Neither subset shares exact trimmed stories with training, development, calibration or the other holdout. Near-duplicates remain possible.

**What short context costs.** On the canonical set, 4,052 stories with 145–288 tokens incurred +0.004318 BPC with the smaller cache. The 526 longer stories incurred +0.003900 BPC. The paired JSON files group entire stories by target count and include plain and calibrated results. These groups are descriptive. Rotary phases and separately fitted copy coefficients also change when resizing. Both models keep a separate 128-ID suffix history.

**Generation quality.** The unedited [D82](primary/seed17.txt) and [D82w108](economy/seed17.txt) samples use seed 17 and a cap of 200 tokens. They share a fluent opening. The story then loses continuity, joins unrelated words and repeats closing phrases. The model never learns an explicit end-of-story target in this training path. A small predictive loss alone cannot establish reliable storytelling.

## What fits

![D82 inference, weight allocation and SRAM savings](architecture.svg)

The five-layer model has 3,576,832 matrix weights. Each layer uses 12 query heads, a single 16-channel key and value pair and a 1,184-channel feed-forward network. The two-bit feed-forward matrices use four signed levels. Attention and the shared 2,048-entry byte-pair embedding and readout use four-bit weights. Keys and values use eight-bit elements with per-vector peaks. The [fixed decoder](../../fixed/README.md) uses signed 16-bit projection inputs, 32-bit dot products, integer attention and an integer sampler. Training uses floating-point gradients on a GPU.

| Resource | D82 | D82w108 |
|---|---:|---:|
| Attention window | 144 tokens | 108 tokens |
| ROM bytes / 16 KiB banks | 1,171,401 / 72 | 1,170,249 / 72 |
| SRAM bytes / 4 KiB banks | 30,976 / 8 | 24,496 / 6 |
| Free bytes in allocated SRAM banks | 1,792 | 80 |
| Memory outlines at assumed dimensions | 5.62471 mm² | 5.38673 mm² |
| Memory plus three engine outlines | 6.10471 mm² | 5.86673 mm² |
| Nominal clocks per token, three engines | 385,957 | 352,477 |
| Clocks with modeled stalls | 391,318 | 357,298 |
| Remaining clocks under the 400,000 limit | 8,682 | 42,702 |

The 10 mm² user region reserves up to 5.65 mm² for memory outlines. Each proposed 16 KiB ROM measures 220 × 295 µm in the plan. With fixed SRAM dimensions, that outline can grow by only **0.54%** for D82 and **5.63%** for D82w108 before hitting the cap. D82w108 has a wider timing margin and a tighter scratch-space limit. Two engines would need 397,348 nominal clocks for the smaller design and 402,169 with stalls, so both choices use three. At 40 MHz the screen permits 400,000 clocks per token for 100 tokens/s. This is an architectural estimate.

**Engineering priority.** Prototype the smaller design's memory path first. Check that every live scratch buffer, alignment constraint and port conflict fits the six banks. Obtain a real ROM macro with pins and characterize access timing. Then route one ROM-to-projection tile with its controller and replay the measured traffic against extracted delays. If scratch allocation needs a seventh bank, reassess the area trade-off before scaling to the full design.

### Checks that ran

- The [primary](primary/banks.json) and [economy](economy/banks.json) banks recovered each logical ROM byte for byte. Replaying 287,008 matrix and scale words at three engines gave at least 24 clocks between requests to the same bank against a 10-clock requirement.
- The first attention cache overwrite passed the independent integer reference and all 11,328 unscaled projection sums across 21 matrices in RTL for [D82](primary/image_check.json) and [D82w108](economy/image_check.json). This covers one actual input vector per matrix in each model. The complete decoder runs in C++.
- On a [matched D82 gate simulation](../../physical/engine/README.md#mixed-precision-on-the-frozen-d82-model), sharing each activation across 16 rows reduced the estimated energy per issued word from 167.554 to 154.771 pJ (7.63%). This is an isolated engine estimate for 336 rows at one token position, excluding the memory system and the rest of the chip.
- The [isolated SKY130 engine](../../physical/engine/README.md) reached global routing with repaired four-corner timing estimates. The narrowest zero-arrival hold margin was 14.8 ps. The earlier baseline detailed route was interrupted with 303 violations on its last completed pass. The repaired layout has yet to finish detailed routing. The [memory plan](../../physical/README.md) uses pinless abstracts. Integrated routing, extracted timing, power delivery, DRC and LVS remain open.

## Search cost and training lineage

Four RunPod RTX 4090s consumed about 17.7 GPU-hours. The change in RunPod balance was **$15.85 of $20** after all four pods were terminated. The account balance was checked again after release. The 93 training runs include 87 multi-query candidates or continuations, five shift-state experiments and one training-only teacher. Thirty additional averaged exports and 75 window changes brought the ledger to 198 records. Excluding the teacher gives 197 scored designs, 156 of which passed the integer selection checks. The search drew 28.84 billion token positions with replacement over 1,765,500 updates. The median logged training time across 45 runs of 10,000 steps was 5 minutes 57 seconds, excluding follow-up ranking and cloud setup.

The winning architecture came from short trial D63. A new 85,000-step run used story-aligned crops and a 750-step exponential average. Its D63pavg weights initialized D80 for 7,500 hard-quantized steps and another average with a 360-step horizon. D80avg scored 0.545369 development BPC. D82 continued those weights with a lower learning rate. **Its best proxy checkpoint came at step 1** of 25,000. The 600-step moving average at the end scored 0.548532. Longer training did not improve that export. This lineage used no teacher. [The checkpoint](primary/weights.pt) contains the learned parameters and repacks exactly to [model.bin](primary/model.bin). The fixed inference image is [fixed.bin](primary/fixed.bin).

## Reading the development evidence

The ledger tracks the completed experiments. Each JSON line contains a training plan, checkpoint metadata, the learning curve for independent runs, a rolling attention or shift-state measurement, and any separate integer replay. Use `night_results.py` to rebuild the ledger from trial folders. The table shows eligible development results. Reuse of the same 192 stories for model selection makes them unsuitable for reporting final quality.

- `dev_bpc` uses packed weights and paged multi-query attention, or a discrete shift recurrence with floating projections. It includes the selected calibration and optional suffix-copy path. The adjacent bank, engine and cycle columns use that family's screen with additional activation-conversion work for MQA.
- `fixed_bpc` uses the independent [fully integer decoder](../../fixed/README.md). Its separate schedule includes coefficient tables, a wider residual and the cost of sampling. `fixed_rom` and `fixed_sram` count bytes. The CSV reports nominal engine counts and clocks. See [the frozen decision](freeze.json) for the stall allowance. Blank integer columns mean a design has no verified fixed-point result here. No performance column is a physical clock measurement.
- `train` marks an independent optimization run. `average` reuses the same steps to export a smoothed set of weights. `resize` changes the rolling window and rebuilds the rotary table without training. A `p` suffix denotes a promoted restart and `s` denotes a fully quantized story-aligned continuation. All model IDs are local to this campaign.

## Early milestone on development

[B2s](B2s/) is a four-layer, 256-wide W4 model with sixteen query heads sharing one key and value head, a 176-token cache and a tied 2,048-entry vocabulary. It scores **0.569284** on development. Its [projection trace](B2s/image_check.json) passed all 7,552 row sums for the first cache overwrite. A 160-token cache scored 0.569486 and saved one SRAM bank. A 128-token cache scored 0.571230 with six SRAM banks and two projection engines under the analytical schedule. Recheck stall margin and integrated area before selecting an engine count.

Generate a story from the repository root. The logical ROM includes the decoder and sampler.

```sh
mkdir -p runs
g++ -std=c++20 -O3 fixed/decoder.cpp -o runs/decoder
runs/decoder --sample results/overnight/B2s/fixed.bin 17 200
```

To reproduce the projection replay, follow [the vector instructions](../../fixed/VECTORS.md) with `results/overnight/B2s` as the trial and `results/overnight/B2s/fixed.bin` as its ROM. The packed training export is `model.bin`. It provides the original signed codes and half-precision coefficients for reproducing the conversion.

## Which interventions paid off?

[Paired comparisons](comparisons.json) use integer probabilities for the same 192 development stories. Negative changes favor the second arm. Each interval resamples the same stories in both arms 10,000 times. These comparisons are exploratory. They do not include uncertainty across training seeds or correction for the full search.

| Change | Before and after | BPC change | 95% paired interval |
|---|---|---:|---:|
| Continue for 5,000 more steps | B2 → B2c | −0.01534 | −0.01782 to −0.01289 |
| Keep samples inside one story for those steps | B2c → B2s | −0.00552 | −0.00805 to −0.00295 |
| Distill from the first step, then run the same continuation | B2s → B60s | −0.00508 | −0.00787 to −0.00236 |
| Average latent weights before quantization | D63p → D63pavg | −0.02570 | −0.02851 to −0.02286 |
| Shorten the cache from 176 to 160 | B2s → B2sw160 | +0.00020 | −0.00021 to +0.00066 |

**Teacher guidance depended on when it was applied.** During a 10,000-step final fine-tune starting at B2s, the two matched seed pairs showed less than 0.0002 BPC improvement on the ordinary checkpoints. The averaged students trained without a teacher won both pairs. The longer B60 comparison above uses a single seed and includes the extra training cost of a teacher. Its decoder is unchanged in size. The teacher alone scored 0.43236 development BPC with floating projections and no sampler adjustment. Its 10,525,056 parameters would consume about 20.1 MiB at 16 bits, far above this project's 1.125 MiB limit.

**Averaging was especially useful for low-bit weights.** D63p and D63pavg come from the same run. The first uses the best checkpoint according to a short-context proxy. The second uses a moving average of the underlying floating weights near the end of hard quantization. Both deploy the same integer format. The improvement includes the checkpoint selection rule. There is no extra model at inference.

**Recurrent state saved SRAM.** The four-layer D31p shift-EMA hybrid reached 0.59181 development BPC using 14,720 SRAM bytes under its own accounting. Its shift recurrence was checked in integer arithmetic, with other operations in floating point. It stays outside the fully integer ranking. The pure shift-EMA screen D30 reached 0.64960. At the same short budget the hybrid D31 reached 0.61851. Their feed-forward sizes also differ.
