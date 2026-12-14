# MEM1 streaming hardware

[The controller](memory.sv) implements both [learned memory predictors](../MEMORY.md) for 2,048 possible tokens. It adds each correction to a pre-temperature Q9 logit in place. The packed ROM selects `writecount` or `keycount` at runtime.

## Interface

Accept `token` and `expected_context` on an edge with `start && ready`. Keep the image fixed throughout a story. The controller checks all four header words before any SRAM access. Invalid headers pulse `done` with `error`. The host checks image length and integrity. For valid requests, `done` pulses with the final write and another request may start one clock later.

Both memory interfaces use 11-bit word addresses and transfer 32 bits with the earliest field in the low bits. The requester needs exclusive access during a job. A ROM read accepted at edge E returns at E+10 and SRAM reads return at E+1. The single SRAM port accepts one read or one write per clock. There is no backpressure.

| SRAM words, exclusive end | Use | Bytes |
|---|---|---:|
| 0–1024 | Paired logits in existing decoder scratch | 4,096 |
| 1024–1200 | Two ring entries per word | 704 |
| 1200–1456 | Eight four-bit evidence codes per word | 1,024 |
| 1456–1584 | Sixteen two-bit counters per word | 512 |

Token zero clears the ring and loads the BOS action. A synchronous active-high reset suppresses requests and clears history. When aborting an active job, drain any outstanding ROM read and restore the original logits before starting again.

Each nonzero input stores its predecessor's action in the high bits of a ring entry. The scanner retains the two older token IDs needed to compare suffixes. One visit takes two clocks for the history read and four clocks each for the evidence and counter updates. In keyed mode the intersection of the stored key and current query can add four. The counter saturates at three. The one-lane readout selects a group offset and gain, applies the centered count with shifts and sign changes, and saturates the signed sum to 16 bits.

## Cycle checks

The four header reads and current action take 55 clocks. A cold start with a nonzero token takes 11 more clocks to fetch the BOS action first. Scratch clearing takes 384 clocks. Every nonzero input adds six clocks for append and scanner initialization. The readout streams 1,280 words spaced ten clocks apart, with ten clocks for launch and drain in the latency calculation.

| Condition | Clocks from acceptance to final write |
|---|---:|
| BOS | 13,249 |
| First nonzero token without BOS | 13,276 |
| Otherwise, n = min(350, nonzero inputs since BOS) | 13,255 + 10n |
| Maximum | 16,755 |

A full scan takes 1,285 ROM reads, 4,125 SRAM reads and 2,109 SRAM writes. The maximum **16,756-clock issue interval** leaves 2,198 clocks within the 18,954-clock branch allowance. For the 160-token D82 KV6 configuration, combining this interval with 373,648 modeled backbone clocks and 5,601 modeled stall clocks gives 396,005 clocks. This estimate depends on memory service and system scheduling.

[The testbench](bench.sv) checks every output and its exact write cycle against the [C++ reference](../memory.hpp), every ROM address and issue cycle, SRAM bounds and transfer totals. It drives unknown values outside response cycles. It also probes malformed headers, reset during a transaction and an extra start while busy.

On development story index 5, the `dj0`, `dj1` and `fr3` KV6 deployments each matched all 841,728 logits across 411 inputs at RTL, with 58 history overwrites per replay. Each used 6,272,049 clocks summed over accepted jobs, excluding the launch edges. These comparisons cover the correction step on one story. Language scores come from software.

## Logical allocation

[The packer](placement.py) reserves the top 25 rows of 72 ROM banks. Side words 0–1599 stripe across banks 0–63. Words 1600–1795 stripe across banks 64–71. Both stripes count down from row 4095. This reserves 7,200 bytes for a 7,184-byte image. The packer reconstructs the entire backbone, verifies every distinct side word, exercises all 512 action addresses on cold and warm starts and replays the matrix access schedule.

For these three deployments the 1,171,913-byte backbone, three alignment bytes and whole-row reservation leave 532 bytes free. The smallest observed same-bank gap is 11 clocks for the branch and 18 clocks for the four-engine matrix replay. The stages use drained memory ports at handoff. The SRAM plan uses 29,952 bytes, including a conservative 256-byte staging reserve, leaving 2,816 bytes in eight banks. Shared scratch wraps from the last 448 bytes of SRAM to logit zero.

## Mapping

[The synthetic receipt](evidence.json) covers two 32-input tests at RTL and on the zero-delay mapped gates. Each stage matched 131,072 Q9 logits, including signed saturation endpoints, all counter values, a cold start without BOS and a four-bit key match.

Yosys 0.52 and ABC mapped 3,034 SKY130 HD cells, including 647 flip-flops. The sum of cell areas is **0.033333 mm²**. OpenSTA 2.0.17 reports +19.7189 ns setup and +0.4332 ns hold slack at typical 1.80 V, 25 °C. The isolated timing model uses an ideal 25 ns clock, 2 ns port delays, 150 ps input transitions and 10 fF output loads. Integrated bank selection, physical memory timing, wiring, clock distribution and other process corners remain unverified.

## Reproduce

Use a fresh output directory for each command. RTL checks require a little-endian host, Python 3.12, g++ with C++20 and Icarus Verilog 12.0. Mapping also needs Yosys with ABC, OpenSTA and the [pinned HD Liberty file](../../rtl/README.md#reproduce-from-the-repository-root). The bank check uses the repository's Python dependencies.

```sh
python -m unittest -v lab.memrtl.test_memrtl
python -m lab.memrtl.synthetic runs/mem1-synthetic \
    --lib runs/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
python -m lab.memrtl.selected runs/winner runs/mem1-rtl \
    --dev data/night/dev.jsonl --story 5
python -m lab.memrtl.placement runs/winner runs/mem1-banks
```

Omit `--lib` to run the synthetic test at RTL only. The selected deployment must contain `deployment.json`, `fixed.bin` and `side.bin`. The script validates their geometry and image digests, compiles the KV4, KV6 or KV8 decoder and traces one development record. The optional `--story` index starts at zero. Without it the script uses the same record selection as [FastState](../FASTSTATE.md#replay-a-selected-deployment). The output includes `evidence.json` for the RTL test and `placement.json` for the bank allocation.
