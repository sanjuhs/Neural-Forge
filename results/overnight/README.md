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
