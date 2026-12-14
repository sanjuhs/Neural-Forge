# Neural Forge · Predictor diversity results

**0.538237 BPC on 2,000 previously unused TinyStoriesV2-GPT4 stories** and **0.541836 on another 1,000**. The primary hybrid reduced loss relative to D82 by 4.51% and 4.59% on the two splits. Development loss fell from 0.544922 to 0.519798, closing 17.3% of the development gap to 0.40. The target remains open.

[Architecture comparisons](EXPERIMENTS.md) · [Reproduction guide](../../lab/README.md) · [Download the offline dashboard](https://github.com/sanjuhs/Neural-Forge/raw/refs/heads/main/results/diversity/dashboard.html) · [Weights](checkpoints/) · [RunPod accounting](runpod.json)

## Frozen, paired comparison

| Decoder | Development · 192 | Test · 2,000 | Confirmation · 1,000 |
|---|---:|---:|---:|
| [D82 control](control/) | 0.544922 | 0.563638 | 0.567892 |
| [Primary · fx1k8w140](primary/) | 0.519798 | 0.538237 | 0.541836 |
| [Economy · gx0k6w124](economy/) | 0.521560 | 0.539797 | 0.543202 |

Lower is better. BPC is total negative log probability in bits divided by the number of original Unicode code points, with a cold start and one prediction per target after BOS. All three decoders used the same tokenizer and story order, and the same D82 temperature and suffix-copy policy. The older D82 scores used different stories. Compare against the control in this table.

| Relative to D82 | Change in BPC | Paired 95% interval | Stories with lower loss |
|---|---:|---:|---:|
| Primary · test | -0.025401 | -0.026209 to -0.024601 | 1,884 / 2,000 |
| Primary · confirmation | -0.026056 | -0.027179 to -0.024936 | 941 / 1,000 |
| Economy · test | -0.023841 | -0.024650 to -0.023039 | 1,845 / 2,000 |
| Economy · confirmation | -0.024690 | -0.025804 to -0.023583 | 915 / 1,000 |

The intervals resample whole stories together across systems, with 10,000 draws per comparison and seed 731. They measure uncertainty from the story sample. Initialization, training randomness and adaptive search are additional sources of uncertainty. The [protocol](../../lab/PROTOCOL.md) chose the lowest eligible integer development score and then the fewest SRAM banks within 0.003 BPC. The [freeze commit](https://github.com/sanjuhs/Neural-Forge/commit/342ff7b9bd11fa1eedf70080d5b2aefb0868a64b) pins both choices, D82, the ledger, images and evaluation code before either new split was scored. Both outcomes are reported with that ordering.

**Which one to build first?** For a memory-constrained prototype, the economy version saves two SRAM banks and one projection engine. Its [paired penalty](economy_vs_primary.json) versus the primary is 0.001559 BPC on test and 0.001366 on confirmation. For that version the first engineering check should be a cycle-by-cycle SRAM allocation with real macro latency, because there are only 112 unused bytes in its six banks. The primary is the choice for the lowest measured BPC and has more modeled clock headroom.

## What the winning design does

1. A five-layer network uses a 224-wide residual stream, 12 query heads and one shared 16-channel key and value pair per layer. The tied token table and attention matrices use four-bit weights. The 1,184-wide feed-forward sublayers use two-bit weights.
2. A ring stores the last 384 visible token IDs. For each possible next symbol, a four-bit state records the strongest recent match to the current one- or two-token suffix and its age. A learned lookup adjusts that symbol's logit. The age and suffix transitions follow fixed rules.
3. The [clearance gate](../../lab/GATE.md) looks at how far each candidate trails the leading neural score and whether the runner-up trails by at least one logit. It selects a learned correction before seeing the next symbol. This adds 6,672 bytes of ROM and 2,048 bytes of working memory including the history.
4. Both finalists adapt the existing D82 checkpoint for 16,000 steps with joint [low-bit code and gain updates](../../lab/SCALE.md), seed 736, a 320-token crop and a 500-step exponential average. The primary trained with a six-bit, 158-slot cache, then switched to eight bits and 140 slots for deployment. Economy trained at eight bits and 140 slots, then switched to six bits and 124 slots. The two checkpoints differ. Their score difference cannot be attributed solely to cache size.

The best model still relies on attention. Pure learned automata fell far behind, while lightweight finite-state memory improved matched neural controls. In a separate pair at the same training budget and 158-slot window, conditioning on the leading score reduced development BPC from 0.523555 to 0.521443. The more elaborate clearance rule lost that specific pair at 0.522016. The [ablation study](EXPERIMENTS.md) separates those experiments from the final selection.

### Where the bits went

In the [development breakdown](development_groups.json), the primary saved about 3,765 bits against D82. Repeats within its 140-token attention window accounted for 2,865 of them. The 793 targets whose most recent occurrence was 141–382 tokens back saved 514 bits, or 0.65 bits per target. This group benefits most per token. This breakdown combines changes to the weights, cache and memory gate. For first occurrences the average saving was 0.02 bits per target.

### SKY130 screen

| Deployment | ROM bytes | SRAM bytes | SRAM banks | Engines | Stressed clocks/token | Tokens/s at 40 MHz |
|---|---:|---:|---:|---:|---:|---:|
| D82 | 1,171,401 | 30,976 | 8 | 3 | 391,318 | 102.22 |
| Primary | 1,177,945 | 32,304 | 8 | 4 | 381,203 | 104.93 |
| Economy | 1,177,433 | 24,464 | 6 | 3 | 393,292 | 101.71 |

All three need 72 ROM banks. The limits were 1,179,648 ROM bytes, 32,768 SRAM bytes and 400,000 clocks including stalls. The two new macro footprints are 5.625 and 5.387 mm² against 5.65 mm² in a 10 mm² design. Both assume an available 16 KiB custom ROM. The primary needs a fourth projection engine, while economy keeps D82's three and saves two SRAM banks. Its tighter six-bank layout leaves just 112 bytes for SRAM alignment and other growth. The primary leaves 464 bytes. The static side-table layouts reserve complete rows and retain 1,460 and 1,972 ROM bytes respectively.

The [isolated confidence-gate controller](../../lab/gatertl/) matched the C++ reference on all 841,728 Q9 outputs per finalist over 411 inputs including 26 ring overwrites. Its worst measured issue interval was 18,356 clocks against 20,864 budgeted. The table retains the conservative allowance. Separate synthetic vectors passed both RTL and mapped gate simulation. The isolated SKY130 HD mapping used 6,866 standard cells with 0.082069 mm² summed cell area. Full-system inference was evaluated with the integer software decoder. Integrated SRAM and ROM access, floorplanning, interconnect, timing closure, power and fabrication remain unverified.

## Real lossless coding

| Development archive | Payload bytes | Payload BPC | Total bytes | Framed BPC |
|---|---:|---:|---:|---:|
| D82 | 10,209 | 0.544974 | 10,625 | 0.567181 |
| [Primary](primary/codec.json) | 9,738 | 0.519831 | 10,154 | 0.542038 |
| [Economy](economy/codec.json) | 9,771 | 0.521593 | 10,187 | 0.543800 |

The arithmetic coder recovered all 192 token sequences and 149,912 original UTF-8 bytes. Each file includes 416 framing bytes for boundaries, version and checks. These measurements assume a pre-shared model. Transmitting a 1.18 MB model solely to compress this small file would cost more than the text itself. The host coder and training are outside the chip budget. The [primary sample](primary/seed17.txt) also illustrates a limitation of BPC. It begins with a coherent scene but contradicts itself about helping a hungry bird.

## Search and cost

Eight RTX 4090s ran **139 training jobs** including 5 stopped at the time limit. Training covered 1,987,050 optimizer steps and 11,932,401,575 scored targets sampled with replacement. The [ledger](ledger.jsonl) adds 57 cache changes, 6 ablations and D82. Of 203 entries, 191 qualified for end-to-end integer ranking. The [curves](curves.jsonl) contain 1,638 training observations. We retained both finalists’ trainable checkpoints in this release. CPU experts, standalone bank replay and [off-chip mixtures](pool.json) are separate comparisons. The new RunPod balance change was **$15.76 of the additional $20** across approximately 17.64 GPU-hours. All eight campaign pods were deleted and zero remained on recheck. This cost excludes the earlier D82 study and local CPU work.

The 28-predictor ensemble reached 0.509949 development BPC in software. The much lower hindsight score requires knowledge of the true answer and is invalid for compression. For another experiment, test whether the informative disagreements between recurrent and attention models transfer into a single small predictor. Compare against the same student and number of updates with only one teacher.
