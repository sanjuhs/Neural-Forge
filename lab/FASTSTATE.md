# FastState · finite memory for token recurrence

The main question is whether a bounded record of earlier text can repair errors after the backbone's attention cache has wrapped. These branches keep a 384-entry ring of token IDs. A shared scoring procedure turns recent events into a four-bit discrete state for each possible output symbol. The state is computed before predicting the next token. BOS clears the history and never counts as an event. Each occurrence uses its distance from the next target, so the current input has age one.

## Two views of the same history

At most 382 candidates are examined. Two extra positions supply older predecessors. The base age band has range 1 through 5 and is computed by adding one for each threshold met to an initial value of one. The thresholds are the backbone's attention window, 48, 12 and 2. Unseen symbols always have code zero.

* **agecopy** compares the one or two tokens preceding each past occurrence to the most recent one or two tokens. Add five times the matching suffix length to the age band and keep the largest resulting code per symbol. A two-token match therefore wins over a more recent one-token match. Equal-length matches prefer recent evidence.
* **agecount** takes the age band of the most recent occurrence. Add five for the second occurrence and another five for any third occurrence. Further hits are ignored.

Each state selects a correction for the candidate's group. Groups are 32 evenly spaced intervals of token IDs. The final change to each candidate logit is its learned bias, an extra learned adjustment for a nonzero state and the selected group correction. Corrections are added before the backbone's temperature and sampling policy. All parameters start at zero. Training fits the correction tables directly from the next-token loss with straight-through quantization. The state transitions themselves are fixed.

[PyTorch](faststate.py) computes all prefixes in parallel. Dense training tensors are temporary host or GPU memory. Training crops longer than the attention window are important for learning the most distant band. [The streaming integer implementation](faststate.hpp) visits each retained occurrence once per input and reuses the same small scratch memory.

## Deployment screen

| Extra allocation, 2,048-token vocabulary | Bytes |
|---|---:|
| Header | 16 |
| Bias and revisit adjustment, two bytes per output | 4,096 |
| State table, 32 groups × 16 codes × two bytes | 1,024 |
| **ROM** | **5,136** |
| History, 384 × two bytes | 768 |
| State scratch, two nibbles per byte | 1,024 |
| Control and staging allowance | 256 |
| **SRAM** | **2,048** |

The correction budget is **17,920 extra modeled clocks**. This reserves 512 clocks for buffer initialization, 12 per history position for scans and state updates, five per output ID and 80 per group for loading a local 16-entry correction table. The ten-clock ROM service period covers one x32 pair of token rows. The group tables each require eight x32 words. This assumes the in-place Q9 logit updates, SRAM reads, shifts, additions and saturation fit between paired ROM reads. The allowance includes staging and control memory. Actual control area, interconnect and timing require separate implementation.

With a 140-token D82 KV8 window, its existing suffix-copy sampler and four engines, the combined estimate is 1,176,409 ROM bytes and 32,304 SRAM bytes in 72 and eight banks. The analytical schedule is 355,038 backbone clocks, 5,301 extra clocks for its stall test and 17,920 for this branch, for 378,259 clocks per token. Keeping the 144-token KV8 window instead requires 33,024 SRAM bytes, which exceeds the eight-bank cap by 256 bytes.

The FST1 image begins with four ASCII bytes and six little-endian unsigned 16-bit fields. The fields are variant index, vocabulary size, ring size, trained context threshold, group count and output fractional bits. Each token then has a signed Q6 bias byte and signed Q5 revisit byte. The final table holds signed 16-bit Q9 corrections, group first and then state. The C++ caller must keep the image alive while using the decoder and check that the vocabulary and context match the backbone. Its `apply(token, logits)` consumes one input and saturates the updated logits to signed Q9.

## Controlled behavior

```sh
OMP_NUM_THREADS=1 python -m unittest -v lab.test_faststate
python -m lab.test_faststate --probe
```

The first command checks prefix causality, resets, ring boundaries, gradients, image sizes and exact Q9 parity under input saturation and multiple wraps. The C++ test needs g++. The optional probe asks which of two equally likely tokens to choose after 256 inputs. The cue task repeats an early trigger. The count task favors the symbol seen twice. Both candidate symbols are older than the 64-token attention window. Each procedure trains for 100 AdamW updates with 16 synthetic length-96 examples per step, learning rate 0.02 and seed 409. Evaluation uses 16 balanced examples with loss measured in bits per binary decision.

| Predictor | Repeated cue | Revisit count |
|---|---:|---:|
| agecopy | 0.104 | 1.000 |
| agecount | 1.000 | 0.104 |

The toy problems isolate two complementary mechanisms. A score of one bit is chance. These results alone cannot establish gains on language.
