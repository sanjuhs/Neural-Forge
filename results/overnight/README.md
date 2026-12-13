# TinyStoriesV2-GPT4 architecture search

[Development table](dev.csv) · [Trial ledger](ledger.jsonl) · [Training and scoring](../../OVERNIGHT.md) · [Integer deployment](../../fixed/README.md)

The ledger tracks the completed experiments. Each JSON line contains a training plan, checkpoint metadata, the learning curve for independent runs, a rolling attention or shift-state measurement, and any separate integer replay. Use `night_results.py` to rebuild the ledger from trial folders. The table shows eligible development results. Reuse of the same 192 stories for model selection makes them unsuitable for reporting final quality.

- `dev_bpc` uses packed weights and paged multi-query attention, or a discrete shift recurrence with floating projections. It includes the selected calibration and optional suffix-copy path. The adjacent bank, engine and cycle columns use that family's screen with additional activation-conversion work for MQA.
- `fixed_bpc` uses the independent [fully integer decoder](../../fixed/README.md). Its separate schedule includes coefficient tables, a wider residual and the cost of sampling. `fixed_rom` and `fixed_sram` count bytes. Blank integer columns mean a design has no verified fixed-point result here. No performance column is a physical clock measurement.
- `train` marks an independent optimization run. `average` reuses the same steps to export a smoothed set of weights. `resize` changes the rolling window and rebuilds the rotary table without training. A `p` suffix denotes a promoted restart and `s` denotes a fully quantized story-aligned continuation. All model IDs are local to this campaign.

## First all-integer model below 0.57 development BPC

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
