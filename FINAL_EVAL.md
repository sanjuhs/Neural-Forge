# Frozen MQA evaluation

Choose the packed image, configuration, paged rotary mode, temperature and optional suffix-copy table on development data. Freeze the decision in the format emitted by `night_select.py --mode paged`. Each invocation evaluates one split. Use this example to benchmark a development prefix.

```sh
OMP_NUM_THREADS=2 python night_final.py runs/winner \
  --selection runs/winner/paged.json --data data --split dev --limit 16
```

For the final evaluation, remove `--limit`, set `--split canonical` or `--split fresh` and specify a new `--out` JSON file for each. The runner checks the image hash, data manifest, decoder size and integer deployment schedule before scoring. The schedule models whole-token cycles and memory under its listed assumptions. It does not establish physical timing.

Each story starts cold. The scorer uses one forward pass per batch and keeps a separate loss per story in source order. All arms share identical logits from int16 projection inputs, signed int32 sums and binary16 scratch storage. Other arithmetic, including normalization and softmax, remains floating point. The CPU optimization performs the integer products and sums in binary64 with an absolute-sum bound below the int32 limit. This is exact because the binary64 significand has 53 bits. A synthetic sequence crossing the cache boundary must match native int32 on every logit and the final position of every projection. Use `--native` for direct int32 throughout.

The report includes plain, temperature-only and selected scores. The paired difference subtracts plain from selected. Negative values favor the selected sampler. BPC and BPB divide total loss in bits by total Unicode code points and UTF-8 bytes respectively. The 95% percentile intervals use 10,000 pairs of bootstrap resamples of whole stories by default. Each draw recomputes both corpus ratios with identical sampled indices. The intervals reflect story sampling for one fixed model. They exclude training-seed variation.
