# SKY130 placement and routing for a W2/W4 projection engine

The [x32 projection engine](../../rtl/README.md) fits a 400 × 400 µm placement with a clock tree, connected power rails and global routing guides. **Detailed routing is still open.** A workspace restart interrupted the baseline with 303 violations on its last complete router pass. The repaired design has only been checked through global routing.

## What changed after placement

The typical corner looked comfortable at 40 MHz. Checking three additional cell libraries exposed 30 slew and four capacitance violations at low voltage. Removing the assumed minimum delay of the upstream source also produced hold failures at every corner. The worst input was the W4 selector.

The engineering change (ECO) returns to the same placement after clock-tree synthesis, with 1,236 sinks and 135 clock buffers. It applies 15% slew and capacitance margins at the slow corner, sets minimum data arrival to zero for repair and targets 0.40 ns hold slack. OpenROAD resized 525 cells, inserted eight design buffers and 735 hold buffers, then legalized the placement and regenerated the guides. It kept the original RTL and cycle counts.

| Per engine | [Baseline](guides.json) | [ECO](eco_guides.json) |
|---|---:|---:|
| Block footprint | 0.160 mm² | 0.160 mm² |
| Occupied area including taps, excluding fillers | 0.083904 mm² | 0.093423 mm² |
| Standard-cell row utilization | 59.99% | 66.79% |
| Estimated wire length before antenna repair | 376.3 mm | 427.2 mm |
| Global routing overflow before antenna repair | 0 | 0 |
| Jumpers and diodes inserted | 93 and 32 | 148 and 208 |
| Remaining guide antenna violations | 0 | 0 |
| Synthetic trace power, 1.8 V at 25 °C | 7.095 mW | 7.542 mW |
| Synthetic energy per issued word including idle clocks | 190.2 pJ | 202.2 pJ |

The [baseline](corners.json) and [repaired](eco_corners.json) reports use the same nominal global-route RC assumptions. Setup and hold use 2 ns input and output delays. The final columns change just the minimum data arrival to zero and check only paths from those inputs. All entries are worst slacks in ns.

| Cell corner | Setup before | Setup after | Hold before | Hold after | Zero input before | Zero input after |
|---|---:|---:|---:|---:|---:|---:|
| Typical, 25 °C, 1.80 V | 16.1632 | 13.8422 | 0.2771 | 0.2771 | −0.8351 | 0.1421 |
| Slow, 100 °C, 1.60 V | 7.9912 | 5.6519 | 0.6021 | 0.6161 | −1.3979 | 0.4659 |
| Fast, −40 °C, 1.76 V | 18.3503 | 15.6094 | 0.1907 | 0.1907 | −0.7033 | 0.0327 |
| Fast, 100 °C, 1.95 V | 19.2218 | 16.9496 | 0.1588 | 0.1588 | −0.6024 | 0.0148 |

The ECO cleared the reported electrical violations for an **11.35% increase in occupied cell area**. The 14.8 ps input hold margin is small enough that extracted wires or a change in clock skew could invalidate it. Earlier repair targets of 0.10 and 0.35 ns gave worst zero-arrival input slacks of −72.5 and +1.5 ps. The 0.45 and 0.60 ns attempts hit OpenROAD GRT-0183 during antenna repair.

## Four engines in the 10 mm² plan

![OpenDB geometry with four 400 µm projection blocks inside the 72-ROM and 8-SRAM plan](overview.svg)

[The geometry check](top.py) snaps one copy to the inner corner of each quadrant in the [72-ROM and eight-SRAM plan](../README.md). OpenDB read back all 84 instance bounds. Each engine has 112 signal pins aligned with met2 tracks, 224 on met3 and two supply pins. After halos and site alignment, 2.3667 mm² of potential rows remain outside the four engines and memory outlines. A 50% utilization assumption allows 1.1834 mm² of additional standard cells. The memory outlines are pinless, and the upper level has no inter-block nets. Pin access, a bank controller, power delivery across blocks and bus routing still need to be demonstrated.

| Baseline placement and power grid | 44 × 44 µm detail |
|---|---|
| ![Full placed block](layout.png) | ![Local interconnect, metal and vias](detail.png) |

KLayout rendered the placed DEF with the pinned HD cell library. The blue and orange grid shows supply straps. There are no detailed signal wires in these views.

## Reproduce from the repository root

Use fresh scratch directories on Linux x86-64. The reference flow used Python 3.12, Icarus Verilog 12.0, Yosys 0.52 with ABC, OpenSTA 2.0.17 for mapping and the [standalone OpenROAD release](https://github.com/Precision-Innovations/OpenROAD/releases/tag/2024-12-14) `v2.0-17598-ga008522d8`. Set `OPENROAD` to an absolute executable path if needed. The scripts use Bash, curl, sha256sum, GNU tar and sed. Allow several GB for databases, waveforms and libraries.

```sh
python3 -m pip install klayout==0.30.5 dataclasses-json==0.6.7
bash physical/engine/run.sh runs/engine
bash physical/engine/corners.sh runs/engine
bash physical/engine/eco.sh runs/engine runs/engine-eco
cat runs/engine-eco/guides.json runs/engine-eco/corners.json
python3 -m unittest physical.engine.test_engine
```

[run.sh](run.sh) accepts an existing [mapping directory](../../rtl/README.md) as a second argument. It verifies checksums for the RTL, mapped netlist, test vectors, Liberty and [OpenROAD-flow-scripts assets](sources.sha256). [corners.sh](corners.sh) downloads about 80 MiB of pinned Google SKY130 source archives, generates four Liberty files and checks their hashes. Set `PDK_CACHE` to the absolute path of a previous `pdk` directory or `CORNER_CACHE` to a previous `corners` directory to reuse these files. [eco.sh](eco.sh) reuses the baseline and corner libraries. Set `HOLD_NS` to explore other targets and `SCREEN_ONLY=1` to skip simulation, power and rendering during a quick timing screen.

[measure.sh](measure.sh) can resume from a build with `grt.odb` and the original input files. To try detailed routing, use `DETAILED=1 bash physical/engine/measure.sh runs/engine` on a separate copy. This experimental path includes an OpenRCX extraction and a public KLayout back-end check. Those downstream stages have yet to run through successfully here. The [interrupted log](detailed-progress.txt) and [last complete report](route_status.json) record 211 shorts and 92 spacing violations in met1 and met2. No detailed wire database survived. Use `python3 /path/to/physical/engine/guides.py --interrupted` in the interrupted build to regenerate the summary.

## Change one scheduling choice on real weights

[B2s](../../results/overnight/B2s/) is a development trial. Its fixed-point decoder provided signed int16 projection inputs at the first cache overwrite, position 176 of development story 0. We took the first 16 output rows of every matrix, including the tied readout. All four runs issue the same 11,264 packed W4 words. Icarus checks each of the 272 results five clocks after its last input word. Each trace covers 11,271 clocks including reset and drain.

* **Row-major** finishes one row before issuing the next. The engine receives the complete activation vector once per row.
* **16-row broadcast** issues the same input lanes to successive row slots while changing the weight word. This is the existing [RTL replay order](../../rtl/image_check.py). [The comparison](schedule.py) permutes complete input records with their expected outputs, preserving each dot product. Both schedules produce the same SHA-256 digest after sorting the input and answer pairs.

| Nominal estimated pJ per issued word | Row-major | 16-row broadcast | Change |
|---|---:|---:|---:|
| Baseline | [164.05](traces/baseline_row_major.json) | [152.68](traces/baseline_broadcast_16.json) | −6.93% |
| ECO | [176.03](traces/eco_row_major.json) | [157.63](traces/eco_broadcast_16.json) | −10.45% |

Across the entire trace, input activation bit changes fell from 513,650 to 32,240. The slot and control inputs changed more often, rising from 1,603 bit changes to 21,193. For this workload, preserve the 16-row order when building the memory controller and measure whether the savings persist through the memory system.

These estimates cover one isolated engine at one input position with nominal guide RC. They deliberately sample the same number of rows per matrix, so they overweight narrow matrices. Address generation, memory reads and any effect on the other engines are outside the simulation. A complete-system energy claim would need those costs and representative token traces.

### Mixed precision on the frozen D82 model

The same experiment on [D82](../../results/overnight/primary/) uses the repaired engine and the first cache overwrite at position 144. Each schedule consumes 7,040 two-bit words and 4,608 four-bit words. Both passed the same 336 row results in 11,655 clocks. The sorted digest of the input and result pairs matches. The table reports estimates at 1.8 V, 25 °C and 40 MHz.

| Estimate or counter | [Row-major](traces/d82_row_major.json) | [16-row broadcast](traces/d82_broadcast_16.json) |
|---|---:|---:|
| Activation input bit changes | 517,680 | 32,910 |
| Weight input bit changes | 185,024 | 182,524 |
| Control input bit changes | 1,987 | 21,937 |
| Estimated engine power | 6.698 mW | 6.187 mW |
| Estimated pJ per issued word, including idle | 167.554 | 154.771 |

The **7.63% reduction** applies to the sampled engine trace only. Keep the 16-row issue order for integration and repeat the measurement with a memory controller, extracted interconnect and multiple token positions. The two formats and matrix shapes have different shares of total work. An equal number of rows per matrix cannot estimate full-model energy.

To replicate this pair after [creating the D82 trace](../../results/overnight/REPRODUCE.md#check-the-bank-images-and-rtl), use the ECO build from above and two new output directories.

```sh
python3 physical/engine/model_trace.py runs/engine-eco results/overnight/primary \
  runs/replay/primary/trace.pt runs/d82-broadcast
python3 physical/engine/model_trace.py runs/engine-eco results/overnight/primary \
  runs/replay/primary/trace.pt runs/d82-rows --row-major
```

### Reproduce the B2s schedule comparison

Generate `runs/B2s.pt` with [the fixed-point trace instructions](../../fixed/VECTORS.md). Use `results/overnight/B2s` as the trial and its `fixed.bin` as the ROM. Run both orders in fresh directories with PyTorch available.

```sh
for design in engine engine-eco; do
  OMP_NUM_THREADS=1 python3 physical/engine/model_trace.py "runs/$design" results/overnight/B2s \
      runs/B2s.pt "runs/$design-broadcast"
  OMP_NUM_THREADS=1 python3 physical/engine/model_trace.py "runs/$design" results/overnight/B2s \
      runs/B2s.pt "runs/$design-rows" --row-major
done
```

## Measurement limits

* The propagated 25 ns clock has 0.25 ns setup and 0.05 ns hold uncertainty. All 297 data inputs have 150 ps transitions. The 38 outputs drive 10 fF loads. Annotation checks exclude only the open outputs of clock-tree balancing loads. The generated libraries issue STA-1173 for zero default fanout load. The check omits the high-voltage cold CCS-noise library and independent wire corners.
* Icarus replays [7,519 synthetic cycles and 802 row completions](../../rtl/vectors.py) against an independent signed-integer oracle. OpenROAD reads a two-level VCD and checks the number of annotated pins against the emitted Verilog. The workload issues 2,456 W2 and 4,556 W4 words with 507 reset or idle clocks. Activity includes random idle data. Zero-delay gates omit delay-induced glitches. The energy figures exclude the memory system, scale application, control and other model operations.
* OpenROAD warns that it skips a LEF58 enclosure form lacking a cut class. Power-grid connectivity is geometric. Detailed DRC, LVS, extracted timing, IR drop, electromigration, density fill, process variation, package design and foundry signoff remain open.
