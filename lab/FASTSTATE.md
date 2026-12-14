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

## Standalone SKY130 implementation

[The FastState RTL](rtl/faststate.sv) updates 2,048 signed Q9 logits in place. Both modes share a history scanner, a 16-entry group table and an 18-bit saturating datapath. The [testbench](rtl/bench.sv) compares every output word and write cycle with the expected values, checks the address and issue cycle of every ROM request, counts SRAM reads and writes, and drives unknown values outside valid read responses.

### Interface and timing

* A rising edge with `ready && start` accepts `token` and `expected_context`. Token zero clears history. Keep the image fixed for the story. The four header checks cover format, mode, vocabulary, history length, context, group count and fractional bits. An invalid header pulses `done` and `error` before writing SRAM. The caller must supply all 5,136 ROM bytes and verify image integrity.
* Each bus uses an 11-bit address for a 32-bit word. The first entry occupies the low bits. A ROM request at edge E returns at E+10. A single-port SRAM read returns at E+1. The controller assumes fixed service with exclusive access. SRAM words 0–1023 are paired logits, 1024–1215 are paired history IDs and 1216–1471 hold eight state codes each.
* `done` pulses with the last write. The next input can start one clock later. Synchronous active-high reset aborts work, suppresses requests and clears history. After aborting, drain the outstanding ROM read before restarting and reload the original logits if any pairs were written.

| Input | Latency from acceptance to final write |
|---|---:|
| BOS | 13,109 clocks |
| Nonzero, with n valid candidates | 13,115 + 6n clocks |
| Maximum, n = 382 | 15,407 clocks |

Here n counts nonzero inputs since BOS, including the current input, capped at 382. Each valid job reads 1,284 ROM words. The longest job also makes 2,815 SRAM reads and 1,663 SRAM writes. The worst **15,408-clock issue interval** leaves 2,512 clocks within the branch allowance. Combining this observed interval with the backbone and stall estimates gives 375,747 clocks for a serialized step. This projection assumes the system provides both memory interfaces on schedule.

### Verification and mapping

The [simulation receipt](rtl/evidence.json) covers **1,814,528 corrected logits per stage** at RTL and on the zero-delay mapped netlist. Both matched the [integer oracle](faststate.hpp). Each mode used 32 synthetic inputs and 411 inputs from development story index 5 with the shared D82 decoder and the published [d4 and d5 images](../results/diversity/controls). The development stream overwrote 26 ring positions in each replay. The combined vectors visited all 16 state codes in each mode. Additional probes exercised four malformed headers, reset during a job and an extra start while busy. The logit replay covers one development story. Corpus BPC comes from software.

Yosys 0.52 and ABC mapped 2,568 SKY130 HD cells including 597 flip-flops. Summing their Liberty areas gives **0.028910 mm²** of standard cells. OpenSTA 2.0.17 reported +16.4563 ns setup and +0.4075 ns hold slack for a 25 ns ideal clock at typical 1.80 V, 25 °C. Port delays were 2 ns, input transitions 150 ps and output loads 10 fF. These figures exclude macro access, bank selection, system integration, placement, wires and clock distribution. Other process corners and physical timing remain open.

### Logical memory placement

The [bank packer](rtl/placement.py) preserves the fixed decoder's striped weights. Side word w maps to bank `w & 63` and row `4095 - (w >> 6)`. This uses only the highest 21 rows of banks 0–63. The [allocation check](rtl/placement.json) recovered both backbones byte for byte and replayed every side read. The minimum reuse interval within one FastState job was 80 clocks per bank. Reserving those rows in full and aligning the backbone leaves 2,996 free ROM bytes. The SRAM plan reserves all 2,048 branch bytes, including the staging allowance, and leaves 464 bytes. The decoder scratch pointer starts at byte 32,320 and wraps past the final 448-byte input vector to put the logit array at byte zero. This check assumes the backbone and branch use the memories at different times.

### Reproduction

From the repository root, the synthetic checks use a little-endian host, Python 3.12, Bash, g++ with C++20 and Icarus Verilog 12.0. The full replay adds the [development file](../results/overnight/REPRODUCE.md), Yosys with ABC, OpenSTA and the [pinned HD Liberty file](../rtl/README.md#reproduce-from-the-repository-root). The bank packer uses the project's Python dependencies.

```sh
python -m unittest -v lab.rtl.test_rtl
bash lab/rtl/check.sh runs/faststate-rtl
DEV=data/night/dev.jsonl LIB=runs/lib/sky130_fd_sc_hd__tt_025C_1v80.lib \
    bash lab/rtl/check.sh runs/faststate-mapped
python -m lab.rtl.placement runs/faststate-banks
```

Use fresh output directories. Omitting `LIB` runs RTL only. Omitting `DEV` selects synthetic inputs only. The mapped replay can take tens of minutes. The scripts write the simulation receipt and the bank allocation alongside their respective generated files.

### Replay a selected deployment

For a new result, point [the selected-image replay](rtl/selected.py) at a directory containing `deployment.json`, `fixed.bin` and `side.bin`. Use a fresh output directory and a development JSONL file with BOS-prefixed `ids` lists. This test takes the KV precision, context and branch mode from the deployment. It checks both image hashes and header compatibility, compiles the corresponding KV4, KV6 or KV8 integer decoder and compares each RTL output against the C++ oracle.

```sh
python -m lab.rtl.selected runs/winner runs/winner-rtl --dev data/night/dev.jsonl
cat runs/winner-rtl/evidence.json
```

The script selects the first story with a history overwrite, falling back to the longest story in a shorter development set. Add `--story 5` to replay a particular zero-based record. The receipt includes the development file hash, record index, input and oracle hashes, compared logits and observed cycle counts. Short stories may finish below the 15,408-clock worst case. This command runs RTL only. The mapped receipt and bank layout above apply to the original d4 and d5 controls.
