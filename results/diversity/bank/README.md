# P5 · Standalone bank of 128 learned automata

The [C++ replay](../../../lab/bank.cpp) reads the [packed finite-state machine](../../../lab/FSM.md) directly. It starts every logit at zero, updates the state from the visible input and predicts the next ID from the state and input command. All 192 development stories start cold. The 40,676 targets span 149,864 original Unicode code points.

| Run | GPU BPC | C++ Q9 logits, FP64 softmax | Integer BPC | Integer BPC erasing state every token |
|---|---:|---:|---:|---:|
| [d0](d0/report.json) · seed 377, step 22,500 | 1.08399339 | 1.08399341 | **1.08399022** | 1.61222541 |
| [d3](d3/report.json) · seed 911, step 16,000 | 1.08717847 | 1.08717849 | 1.08718021 | 1.57369694 |

Both GPU checkpoints used averaged weights. The individual target and maximum log probabilities from the FP64 replay matched the archived GPU float32 values to within 0.00000101 nats. The integer replay uses the same 128-entry exponential table and 52-bit normalization as D82 with temperature 1 and no suffix copy. Neither run needed a target probability floor. D82 supplies only the 256-byte table and 12,489-byte token decoder. No D82 weights participate.

**Memory helped, but writes were short-lived.** Clearing every lane before each visible token increased d0's loss by 0.528 BPC. This intervention preserves learned weights and the current input, and measures dependence on retained state. A separately trained memoryless control could behave differently. Across 5,206,528 lane observations per run, the current and previous eight inputs supplied 92.65% of the most recent writes in d0 and 92.86% in d3. Only 0.44% and 0.59% of lanes retained a write older than 32 steps. A lane's last write age counts overwrite commands even when the stored sign stays the same.

The first 32 targets in each story cost 2.895 bits per token under d0. Targets 33–144 cost 4.028 and later targets cost 4.451. A previously seen token cost 3.579 bits on average, compared with 4.461 for a token's first appearance. These descriptive groups differ in content and difficulty. No target category is available to the model before prediction. We tested that idea with two additional runs.

The learned image occupies 229,904 bytes. With the shared tables the total is 242,649 bytes, equivalent to 15 whole 16 KiB ROM banks before alignment. The [model cost calculation](../../../lab/fsm.py) estimates 125,440 clocks for command processing and projections. Sampling, output storage, control, placement and end-to-end timing still need separate verification. The replay's diagnostic caches and GPU traces are host-only.

## Slower learned writes

Keeping the d0 seed and training schedule fixed, we [capped the write frequency](../../../lab/SLOW.md) of specific lanes using the training prior. Both models still emit the original NFS1 format. The percentage below measures the fraction of lane observations retaining a write older than 32 inputs. Lanes with no write count in the denominator.

| Training rule | Integer development BPC | Write older than 32 inputs |
|---|---:|---:|
| d0, unconstrained | 1.083990 | 0.44% |
| [az0](az0/report.json), 96 capped lanes | 1.094717 | 10.28% |
| [az1](az1/report.json), 32 capped lanes | 1.086497 | 4.38% |

Longer retention worked mechanically. Prediction worsened slightly in this single matched seed. The available state space, readout and choice of what to store merit further investigation.

## Reproduce

Start at the repository root with a prepared `dev.jsonl` from [data preparation](../../overnight/REPRODUCE.md). The replay checks that the original development counts match, tests the two log probabilities for every token and prints JSON. Each `side.bin` is an inference image. Each `dev.bin` contains the GPU target and maximum log probabilities as little-endian float32 pairs. The expected token-stream SHA-256 is `ff678b78029c08f817d09199863e35fdd20e350dafea59737ed7e07a4811cde0`.

```sh
mkdir -p runs/bank
sha256sum -c results/diversity/bank/checksums.sha256
g++ -O3 -march=native -std=c++20 lab/bank.cpp -o runs/bank/replay
python - <<'PY'
from pathlib import Path
import json
from lab.test_codec import pack_stories
rows = Path('data/night/dev.jsonl').read_text().splitlines()
Path('runs/bank/tokens.bin').write_bytes(pack_stories(json.loads(r)['ids'] for r in rows))
PY
sha256sum runs/bank/tokens.bin
for id in d0 d3; do
  dir=results/diversity/bank/$id
  runs/bank/replay "$dir/side.bin" runs/bank/tokens.bin \
    results/overnight/primary/fixed.bin "$dir/dev.bin" > "runs/bank/$id.json"
done
```
