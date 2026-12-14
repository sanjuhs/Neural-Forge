# P5 · Training for longer-lived bits

In the [two original bank runs](../results/diversity/bank/README.md), less than 0.6% of lane observations retained a write more than 32 inputs old. Does reserving lanes for rare events improve compression? These [training variants](slow.py) change which input tokens can write each lane. The deployed circuit and [NFS1 image layout](FSM.md) stay the same.

| Training variant | Deployed FSM | Constrained lanes | Unrestricted lanes | Target periods in tokens |
|---|---|---:|---:|---|
| `slow128` | bank128 | 16 per group | 32 | 192, 96, 48, 24, 12, 6 |
| `mixed128` | bank128 | 8 per group | 96 | 128, 64, 32, 16 |
| `slow8` | latch8 | 1 per group | 2 | 192, 96, 48, 24, 12, 6 |
| `slowpair8` | pair8 | 1 per group | 2 | 192, 96, 48, 24, 12, 6 |

The training prior is a table of 2,048 positive little-endian uint16 frequencies. The campaign file [prior.bin](../results/diversity/prior.bin) has SHA-256 `b9769ecbf0cf7daeaa12d12a5cbaccb4a712c4d68b2a3c8a559d4d9a22841676`. The loader prefers `prior.bin` in the working directory on the worker and otherwise uses `results/diversity/prior.bin` at the repository root.

## How the constraint works

1. Ignore BOS when summing the prior. A lane with period *T* has an integer write budget of ⌊total frequency / T⌋. Ignore candidate tokens heavier than a quarter of this budget to prevent a single common token from occupying the entire allowance. For tiny test vocabularies, both thresholds have a lower bound of the least positive non-BOS mass.
2. Rank eligible token IDs by descending learned gate score for this lane, breaking ties by ascending ID. Admit the longest prefix whose cumulative frequency fits the budget. The chosen prefix changes as the scores train. On this prior its total frequency falls between 75% and 100% of the budget. The projection only uses learned scores and the fixed prior, so future tokens and other batch members cannot influence a prediction.
3. Center each eligible gate score on the last admitted score and give it a small signed margin when needed to preserve the ranking at ties. Double the slope for these gates, stop gradients through the cutoff and use the existing straight-through scan. The hard write-rate constraint applies at `q=1`. During warmup the soft gate can still perform fractional writes. All sign bits, BOS commands and unrestricted lanes use the original parameterization.
4. Export hard commands with `model.pack()`. Sorting and the prior are training and export costs only. Each standalone image uses 229,904 bytes and each small residual uses 8,224 bytes. The existing estimates for state, clocks and other system components still apply.

The constraint applies to expected write frequency under the training prior. It guarantees no minimum hold time on an individual story. For example, under independent draws with write probability 1/192 a write would survive another 144 inputs about 47% of the time. Real token frequencies vary by story, repeated events can replace the same bit immediately, and every BOS clears the state. A higher share of long-lived writes alone cannot establish better BPC.

## Running and checking

Use the same training schedule and seed as the corresponding unrestricted run, changing only the variant. Train the two bank variants alone. Use the small variants as corrections to the identical frozen backbone in each comparison. To reconstruct a PyTorch checkpoint, instantiate the same training variant with the same prior. The state dictionary stores raw scores at `parametrizations.command.original`. An exported NFS1 image needs no prior or variant-specific decoder.

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_slow lab.test_fsm
```

The tests independently unpack every deployed write flag and measure its frequency mass. They exercise gate ties, token eligibility, gradients, causal prefixes, BOS resets, averaged checkpoints and byte parity with an ordinary FSM carrying the projected commands. The original FSM suite also checks the C++ decoder. For a trained standalone image, run [bank.cpp](bank.cpp) with the accompanying GPU trace as in the [baseline replay](../results/diversity/bank/README.md). Compare BPC, per-position loss and the fractions of all lane observations older than 32 and 144 inputs. Keep never-written lanes separate.
