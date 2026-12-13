# TinyStories overnight experiment

Can a language model reach **0.40 bits per Unicode code point** with at most 72 ROMs (16 KiB each), 8 SRAMs (4 KiB each) and 5.65 mm² of memory macro outlines? These are screening limits for a 10 mm² SKY130 user region. Training runs off chip. At inference, the model generates from a beginning symbol with all weights and decoder data resident.

## Reproduce a trial

Install the requirements with an appropriate PyTorch build. The campaign used PyTorch 2.8, CUDA, BF16 autocast in training, and FP32 for initial screening of packed weights. The two final evaluations use the [fixed-point C++ decoder](fixed/README.md). See the [campaign report](results/overnight/) for the frozen choices and reproduction instructions. The default training invocation below needs a GPU. Preparation uses the public TinyStoriesV2-GPT4 text at a pinned revision. Keep run directories separate.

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

The initial screen in `night_select.py` estimates float-reference cycles. Promotion charges additional conversion work through `night_integer.schedule`. The frozen choices use `fixed.cost.schedule` with the stall allowance from `night_freeze.py`. This last calculation determines the reported engine counts.

## Vocabulary and training interventions

Run `night_data.py` with `--vocab 1024` or `--vocab 4096` in its own data directory, then run `night_expand.py` on the resulting prefix. The tokenizer fitting subset and original train and evaluation stories remain fixed. Run `night_search.py` with the matching Dmicro (1,024) or Amicro (4,096) spec and its own data and calibration paths. The models use different output heads and feedforward widths to pay for vocabulary storage. Matching token budgets across vocabularies does not match the number of original characters.

The teacher experiment chooses the best eligible student in a predeclared pool and keeps starting weights, minibatch sampling and inference format fixed within each seed. The 10,525,056-parameter teacher trains without weight or cache quantization. It never enters a hardware ranking. For each of two seeds the control fits hard targets. Its paired student also learns the teacher's token distribution, with equal weighting. This changes training work and leaves inference unchanged. A second export exponentially averages the underlying float parameters at intervals of 16 hard training updates, then quantizes the final average. Compare each export to its own control.

```sh
python night_distill.py campaign/teacher.json --root runs/search \
  --data data/full --calibration data/night --wall-seconds 8500
```

The parent must have its original `best.pt` training checkpoint in the search directory. A packed model alone cannot restore the training parameters. The [integer decoder](fixed/README.md) generates samples directly from the published ROMs. The [mixed-arithmetic scorer](FINAL_EVAL.md) and [earlier generation demo](GENERATE.md) describe the previous screens.

## Follow-up comparisons

After the 60k-step phase, `night_refine.py` takes a completed training directory or a single-promotion `.result.json`. It resumes from the chosen training checkpoint with hard quantization, story-aligned batches and a separate moving-average export. Each is recalibrated on the reserved calibration stories. Run `night_score.py` and `night_select.py --mode paged` separately for any averaged checkpoint created by `night_search.py`.

The Cstories and Dstories specs train from the beginning with one story per crop and screen designs near the stronger dense and mixed-precision branches. The B2c continuation in `campaign/teacher.json` controls for extra training in B2s. They share a starting checkpoint, update count, peak learning rate, seed and number of sampled positions. B2s masks unavailable history and padding, so the number of scored tokens differs. `night_effect.py BEFORE.json AFTER.json` computes a paired whole-story bootstrap of the change in integer BPC. Negative values favor the second model. Compare runs with the same original stories, trimming rules and ordering.

## Model and hardware branching

`night_branch.py` reads a completed short-run cohort, selects its lowest eligible paged development BPC, and changes a main dimension or the feed-forward quantization. Each proposed model also has its feed-forward width and context sized to fit both the training-time memory screen and the fixed-point schedule. The generator keeps new designs below 390,000 analytical clocks with four projection engines, supports an exclusion set for other active experiments, and writes a search specification for `night_search.py`. Its parent score uses the regular paged measurement because integer replay can finish later. Only integer replay can qualify a final MQA deployment.

```sh
python night_branch.py results/overnight/ledger.jsonl A4 A6 --steps 60000
python night_branch.py results/overnight/ledger.jsonl D6 D7 --steps 60000 --exclude-spec campaign/Cstories.json
```

The [A6 search](campaign/A6.json) uses 4,096 entries and the [D7 search](campaign/D7.json) uses 2,048. The narrow D7 neighbor reduces model width while keeping more than 1,100 feed-forward channels. Duplicate screen configurations are skipped. All generated designs use an aligned crop per story and a longer restart with a moving-average export. The same optimization seed controls each screen. This heuristic samples a local neighborhood and cannot establish a global optimum.

For a teacher-only comparison, `python night_reference.py runs/search/Bteacher --data data/full` reports all development targets under a rolling causal mask. The teacher does not participate in promotion. Trial B60 repeats B2's initialization, sampler and schedule with teacher guidance throughout and saves an additional moving-average checkpoint.

## Final decision rule

The search considers both quality and hardware cost. Before either holdout, run `python night_freeze.py results/overnight/ledger.jsonl` once the completed integer replays have been recorded.

1. Require a complete integer deployment with both parity checks, no zero-mass target floors and a passing memory screen. Require some engine count to meet 400,000 clocks even in the [stall sensitivity case](rtl/helpers/README.md). That case adds nine clocks per 32-row projection slab, one per four-head tile and one per tile position. Use the smallest passing engine count for each candidate.
2. Freeze the lowest measured integer development BPC as the primary result.
3. Also freeze an economy alternative if a smaller outline is available within 0.005 development BPC. Minimize ROM and SRAM outlines plus 0.160 mm² per engine, breaking ties by BPC. This is a floorplan proxy for resource use, not a financial or energy estimate. It excludes shared helpers, control, halos and wiring.
4. Save both ROM hashes, evaluation policy hashes and executable hashes. Evaluate these decisions on the 5,000- and 1,000-story splits without further tuning or reranking.

All BPC results are model cross-entropies on text. They exclude the cost of transmitting the model, framing and compression-coder overhead. Generative quality also depends on properties that a likelihood score cannot measure.
