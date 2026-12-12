# Sample a packed model on CPU

Use a multi-query attention trial from [the overnight experiment](OVERNIGHT.md). The trial directory needs `plan.json`, `model.bin` and the matching `paged.json`. The data directory needs `decoder.bin` and `metadata.json`. Include `tokenizer.json` for prompts. The demo reads no story files or training checkpoints.

```sh
OMP_NUM_THREADS=1 python night_generate.py runs/B0 --data data/night \
  --prompt "Once upon a time" --seed 17 --max-new 200 --stats
```

Omit `--prompt` to begin from the start symbol. To test the separate BOS-pinned variant, add `--selection runs/B0/selection.json`. The sampler keeps the chosen temperature and copy policy fixed. It stops on the story separator or token limit. Standard output contains the prompt and completion. Optional timing on standard error includes prompt processing and excludes model loading.

The CPU implementation uses int16 inputs and int32 sums for learned projections, binary16 scratch rounding, and an int8 rolling key/value cache with binary16 scales. The optional copy mechanism retains only the most recent 128 text IDs. Decoder state resets between samples. Floating-point attention reductions can round differently from batched evaluation, especially after a cache wrap. Use [the frozen scorer](FINAL_EVAL.md) for benchmark comparisons.
