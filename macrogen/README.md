# MacroGen memory trade-offs

**How much extra ROM can a decoder actually read?** A bank that stores 20% more bits per mm² could add 224 KiB to this floorplan. In the one-consumer example only about 20 KiB of that increase could cross the bus every decoding step.

This is an opt-in sensitivity analysis. It leaves the official 72 ROM / 8 SRAM limits, training, BPC rankings and promotions unchanged. Every result has `frontier_eligible: false`, including results with measured inputs.

```sh
python -m macrogen.compare
python -m macrogen.compare --engines 2
python -m macrogen.compare --sram-bytes 34816 --sram-transfer-bytes 4096
python -m macrogen.compare --table macrogen/macro_table.json --reserve-cycles 120000
python -m unittest macrogen.test_compare
```

## Read the example

Hold the eight 4 KiB SRAMs constant. Fill the remaining 5.65 mm² memory allowance with complete 16 KiB banks, rejecting groups that cannot fit the [four-quadrant placement](../physical/README.md). The hypothetical ROMs divide the reference width by 1.10 or 1.20 and round up to a 5 nm grid. Their height, reissue interval and halo stay fixed. No measured improvement is assumed.

| ROM density | Banks | Additional ROM | Row area at 65% fill | Min. cycles with one consumer | Min. cycles with two |
|---|---:|---:|---:|---:|---:|
| Reference | 72 | 0 KiB | 1.995 mm² | 394,921 | 247,465 |
| +10% | 79 | 112 KiB | 1.985 mm² | 423,593 | 261,801 |
| +20% | 86 | 224 KiB | 1.970 mm² | 452,265 | 276,137 |

The illustrative workload reads every ROM word once per step, with 100,000 additional serial cycles reserved for all other work. A 40 MHz clock gives 400,000 cycles at 100 steps/s. One 32-bit consumer can read at most 1,199,964 bytes after the reserve and pipeline fill. Both denser cases exceed the deadline. Sparse lookups could use the remaining capacity without reading it all every step. Another option is a second consumer, whose area and wiring still need to be measured.

Each burst uses the largest of three lower bounds from group ports, bank reissue spacing and bus width, plus first-word latency minus one. Optional SRAM transfers use one 32-bit consumer and run separately. Adjust the reserve to avoid double counting. The slower declared clock limit caps both banks and the device. These bounds omit access conflicts, stalls and routing. A value below the deadline only justifies a schedule experiment.

Adding a 2 KiB state matrix to an already full 32 KiB SRAM requires a ninth bank. That hypothetical trade removes two ROMs in each row of the example. Select the mix with actual held-out model scores and mapped logic before changing any project limits.

## Supply a table

The [example](macro_table.json) and [strict reader](table.py) define version 1. Use a local copy under `runs/` for private measurements. Every ROM and SRAM pair gets its own scenario.

* Use `process: "sky130A"`, unique IDs, positive integer counts, and a full bank with periphery included. `depth × word_bits / 8` must cover at least 16 KiB for ROM or 4 KiB for SRAM. Supported single-port banks have 32, 64 or 128 data bits. A small array benchmark alone cannot qualify a target bank.
* Use `width_nm` and `height_nm` for the full bounding box. The reader rejects off-grid dimensions and gross unit errors below one 130 nm square per stored bit. This permissive sanity check says nothing about achievable bitcell size. The more conservative of the two per-side `halo_x_nm` and `halo_y_nm` values applies to both types on each axis.
* `banks_per_group` banks share `ports_per_group` word issue ports. Groups are indivisible for capacity. `fmax_hz` limits the interface clock, `issue_cycles` is the minimum spacing on a single bank, and `latency_cycles` counts through arrival of the first word. A wide word still needs enough 32-bit consumers.
* `evidence` labels **geometry** (dimensions, depth and word width), **timing** (clock, issue and latency), and **placement** (group ports and halo) independently as `reference`, `speculative` or `measured`. Include a descriptive `source`. Leave `receipt_sha256` null if nothing was measured.

For a measurement, place a JSON receipt beside the table in `receipts/<sha256>.json`. Use its exact file SHA-256 as the filename stem and as the bank's `receipt_sha256`. The receipt has exactly three keys.

| Key | Required value |
|---|---|
| `process` | `"sky130A"` |
| `bank` | The complete bank record excluding `receipt_sha256` |
| `reports` | One object per measured category, each with the raw report's `sha256` and nonempty `conditions` text |

Record the tool revision, bank layout, voltage, load, temperature and relevant corners in the conditions. The reader verifies the receipt hash and exact bank identity. Raw report digests are provenance claims. Review the underlying reports separately, including DRC, LVS, extracted read timing and final routing. No measurement label constitutes signoff.
