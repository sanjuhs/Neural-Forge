# GAT1 confidence gate hardware

[The controller](gate.sv) implements both [confidence gate predictors](../GATE.md) for a 2,048-token vocabulary. It combines the learned gate with the existing agecopy terms before a single signed 16-bit saturation. It consumes the backbone's unmodified signed Q9 logits and writes the corrected Q9 scores back to the same addresses.

## Interface

A rising edge with `ready && start` accepts `token` and `expected_context`. Keep the ROM fixed for a story. The header supplies the mode, vocabulary, ring length, context, group count and fractional width. Unsupported headers pulse `done` and `error` before any SRAM access. The host verifies the image length and digest.

Each bus uses an 11-bit word address and 32-bit data with the earliest entry in the low bits. A ROM request at edge E returns at E+10. The SRAM port accepts one read or write every clock and returns read data at E+1. Both ports require exclusive access with fixed service. The last logit write pulses `done`. The next job may start one clock later.

| SRAM word range | Use | Bytes |
|---|---|---:|
| 0–1023 | Paired logits in existing backbone scratch | 4,096 |
| 1024–1215 | Two ring entries per word | 768 |
| 1216–1471 | Eight four-bit evidence codes per word | 1,024 |

Token zero clears the ring. Active-high synchronous reset suppresses requests, cancels work and clears history. When aborting, drain outstanding reads and restore the unmodified logits before restarting.

## Cycle accounting

The agecopy engine scans up to 382 recent occurrences using two extra positions for suffix comparisons. Each visit takes six clocks. The peak pass makes 1,024 consecutive paired reads. Separate even and odd reductions retain the top two values per lane, including ties. After draining the last read, the controller merges the candidates and selects the confidence bank. These three extra clocks bring the peak pass to **1,027 clocks**.

At a band boundary the readout fetches a 128-byte gate row. Each group then reads eight offset words and 32 token coefficient pairs. Confidence selection happens once per prediction. Only the selected bank contributes reads. Deficits use widened subtraction before conversion to the unsigned range 0–65,535. One signed lane handles both candidates over each ten-clock ROM service interval.

| Quantity | Margin | Clearance |
|---|---:|---:|
| Packed side bytes | 6,160 | 6,672 |
| ROM reads per job | 1,540 | 1,476 |
| BOS latency | 16,697 | 16,057 |
| Maximum latency to final write | 18,995 | 18,355 |
| Maximum issue interval | **18,996** | **18,356** |
| Original branch allowance | 21,504 | 20,864 |
| Clocks left within allowance | 2,508 | 2,508 |

For any nonzero input add six clocks to the BOS latency for append and initialization, then six per occurrence. A full 384-token history takes 3,839 SRAM reads and 1,663 writes. Substituting these upper bounds into the four-engine KV6/158 estimate, with 371,788 backbone clocks and 5,571 stall clocks, gives 396,355 for margin and 395,715 for clearance. These are serialized projections. The estimates depend on system scheduling and memory service.

## Verification

[The testbench](bench.sv) uses a serial top-two search on the original inputs to predict the bank selection and address stream. It checks each request cycle, every peak-read address, each write time and the 2,048 corrected logits per job against the [C++ oracle](../gate.hpp). It counts SRAM transfers and drives unknown data outside valid read responses. Probes cover four malformed headers, reset in flight and an extra start while busy.

[The synthetic receipt](evidence.json) covers 16 inputs per mode at RTL and on zero-delay mapped gates. Every stage matched 65,536 logits. Inputs include ties, negative maxima, the full 65,535 difference, exact deficit thresholds and lead values of 511, 512 and 513. Seven clearance inputs selected the upper bank. Both signed saturation endpoints were reached.

On development story index 5, KV6/158 deployments `cg1` and `cg2` each matched all 841,728 oracle logits over 411 inputs at RTL. Each history overwrote 26 positions. The clearance gate selected its upper bank on 233 of those inputs. Both the synthetic and development checks cover only the logit correction. Corpus scores come from software.

## Timing and allocation

Yosys 0.52 with ABC produced 6,866 SKY130 HD cells, including 1,803 flip-flops. Their Liberty areas sum to **0.082069 mm²**. OpenSTA 2.0.17 reports +17.4000 ns setup and +0.4075 ns hold slack at typical 1.80 V, 25 °C. The isolated model uses an ideal 25 ns clock, 2 ns port delays, 150 ps input transitions and 10 fF output loads. Bank selection logic, physical memory timing, clock distribution, routing and other corners remain unverified.

[The bank packer](placement.py) splits each side image into two stripes. The first uses all reserved rows of banks 0–63. The second uses banks 64–71. Both count down from row 4095. Margin reserves 22 complete rows and clearance reserves 24. The packer recovers the decoder image byte for byte, checks the matrix replay and reads every side word, including both possible clearance banks in separate passes. At handoff, both stages assume drained memory ports.

With the 1,171,849-byte `cg1` backbone, three alignment bytes and a 6,336-byte side reservation, 1,460 ROM bytes remain free. The minimum same-bank gap is 80 clocks in the margin readout and 18 clocks over 287,008 matrix words. SRAM uses 29,224 bytes including the 256-byte staging reserve and leaves 3,544 bytes in eight banks. For `cg2`, the 6,912-byte side reservation leaves 884 ROM bytes. Its clearance readout has a minimum same-bank gap of 80 clocks.

## Reproduce

From the repository root use a little-endian host, Python 3.12, g++ with C++20 and Icarus Verilog 12.0. Mapping also needs Yosys with ABC, OpenSTA and the [pinned SKY130 HD Liberty file](../../rtl/README.md#reproduce-from-the-repository-root). Use the project's Python dependencies for the bank check. Choose a fresh output directory for each command.

```sh
python -m unittest -v lab.gatertl.test_gate
python -m lab.gatertl.synthetic runs/gat1-synthetic \
    --lib runs/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
python -m lab.gatertl.selected runs/winner runs/gat1-rtl \
    --dev data/night/dev.jsonl --story 5
python -m lab.gatertl.placement runs/winner runs/gat1-banks
```

Omit `--lib` for synthetic RTL only. The selected deployment directory must contain `deployment.json`, `fixed.bin` and `side.bin`. The script checks the image hashes and configuration, builds the KV4, KV6 or KV8 integer decoder and tests one development story. The optional `--story` uses a zero-based index. Without it the first story that overwrites a ring entry is preferred, with the longest story used if none do. The simulation scripts save `evidence.json`. The packer writes the bank images and `placement.json`.
