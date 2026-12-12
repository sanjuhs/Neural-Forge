# TinyStories overnight experiment

Can a language model reach **0.40 bits per Unicode code point** with at most 72 ROMs (16 KiB each), 8 SRAMs (4 KiB each) and 5.65 mm² of memory macro outlines? These are screening limits for a 10 mm² SKY130 user region. Training runs off chip. At inference, the model generates from a beginning symbol with all weights and decoder data resident.

## Reproduce a trial

Install the requirements with an appropriate PyTorch build. The campaign used PyTorch 2.8, CUDA, BF16 autocast in training, and FP32 for final evaluation of packed weights. The default training invocation below needs a GPU. Preparation uses the public TinyStoriesV2-GPT4 text at a pinned revision. Keep run directories separate.

```sh
python -m unittest -q
python night_data.py --data data/night
python night_train.py --data data/night --out runs/B0 --steps 8000 --every 800 \
  --config '{"depth":4,"ff":704,"bits":4}'
python night_score.py runs/B0 --data data/night
python night_select.py runs/B0 --mode anchor --data data/night
python night_select.py runs/B0 --mode paged --data data/night
```

To train on the full corpus, run `python night_expand.py --data data/night --out data/full`, then change the training command to `--data data/full`. Evaluate with the original `data/night` directory for access to the raw calibration slice. The full bundle preserves the prefix tokenizer and training token IDs.

## Which score matters?

* **Training proxy** splits stories into independent chunks. Quantized weights and cache are active even during the ramp. Only fully quantized updates can win a checkpoint.
* **Development** uses all 192 stories at nonempty indices [6200, 6392). Run `night_score.py` for the initial wraparound design. Use `night_select.py` to evaluate both the BOS-pinned cache and the rolling cache with 32 rotary pages. Both use the same bounded key/value memory. A small lookup adds page angles to within-window angles. Compare a plain decoder to a same-story copy mixture. Temperature and the 30 copy coefficients are fitted only on [6500, 6596).
* **Final** uses [10000, 15000) and [15000, 16000) only after freezing the candidate. These are held out of this search. All validation stories are excluded by exact text match from training. Normalization trims surrounding whitespace and skips empty records.

Predict every text token exactly once, including the first after BOS. Start with an empty cache per story. Padding and EOS contribute no targets. Sum negative log probabilities in bits, then divide by original Unicode code points for BPC and UTF-8 bytes for BPB. Arithmetic and tokenization change the distribution, so comparisons require the identical text and target convention.

## Silicon accounting

The tied vocabulary uses one table. Each packed matrix has one binary16 scale per row. Two-bit codes represent four signed levels, and four-bit weights use symmetric signed quantization. K/V use one signed byte per channel and an independent binary16 scale per token and vector. Norms and rotary constants are binary16. The 2,048-entry packed byte-decoder table, phase pages, aligned temperature and optional copy table consume ROM. The copy ring costs 256 SRAM bytes. A token step uses the existing cache. It never recomputes the full prefix.

[Projection RTL and isolated cell mapping](rtl/README.md) exercise the two low-bit formats. [The analytical schedule](night_cost.py) accounts for ROM cooldown, separate SRAM service and readout. It assumes register staging, packed layout and parallel arithmetic. Physical fit depends on the complete logic, routing and power delivery. No whole-chip signoff is implied.

## Branching and promotion

The archived A0 through D1 screening runs and A2 through D2 scale runs use contiguous token draws from packed stories. The second phase compares each longer-trained candidate against a separate fully quantized continuation with `--stories`. In that mode a third of draws start at BOS, no loss crosses into the next document, padding is ignored and the first quarter of an interior crop (up to 32 tokens) supplies history without contributing loss. Compare scored targets separately from tokens drawn.

For each campaign spec, run from this directory, for example:

```sh
python night_search.py campaign/B.json --root runs/search --data data/full --calibration data/night --wall-seconds 9500
```

A bounded search uses independent short trials, filters candidates with the integer-activation schedule, records their trade-offs over BPC, whole banks, engines and cycles, and promotes the strongest viable branch. Each provided spec restarts its winner with a longer schedule. The wall limit only controls local training subprocesses. It cannot release cloud resources. An external provider deadline is necessary to bound cloud charges. `night_window.py` can also resize a trained window without changing any learned weights.

The initial screen in `night_select.py` estimates float-reference cycles. The promotion and final gates charge additional activation conversion work through `night_integer.schedule`. Their engine counts can differ. The latter takes precedence for hardware conclusions.
