# How much room remains for logic?

The 72-ROM, 8-SRAM case leaves **3.069 mm² of candidate standard-cell rows**. At 65% row utilization that gives **1.995 mm² of cell area**. For a hypothetical 2.0 mm² mapped design, the memory budget passes and the logic estimate fails. Dropping two ROMs and one SRAM raises the estimate to 2.179 mm².

![Plan with 72 blue ROMs, eight amber SRAMs and available rows in green](example.svg)

## Run from the repository root

The standard library is enough for layout, row counting, SVG, LEF and DEF generation.

```sh
python -m physical.screen --rom 72 --sram 8 --logic-mm2 2.0 --out runs/plan72
python -m physical.screen --rom 70 --sram 7 --logic-mm2 2.0 --out runs/plan70
python -m physical.screen --rom 72 --sram 8 --halo-x 12 --halo-y 16
python -m unittest physical.test_layout
```

To check the files with OpenROAD, use its optional Python bindings in a compatible environment. The tested wheel supports Linux x86-64, glibc 2.38+ and CPython 3.10+. The check reads the generated LEF and DEF, compares OpenDB's instance and row bounds with the plan, verifies halo clearances and calls `check_placement`. Read `screen.json` for machine-readable output.

```sh
python -m pip install openroad==0.0.1
python -m physical.screen --rom 72 --sram 8 --out runs/plan72 --openroad
```

## Geometry and assumptions

* The user region measures 2,920 × 3,424.655 µm, just under 10 mm². All memory instances face north.
* Each 16 KiB mask ROM uses the project's custom 220 × 295 µm planning outline. A different implementation needs a new outline. Each 4 KiB single-port SRAM uses 387.870 × 306.775 µm from the [CF_SRAM_1024x32 LEF](https://github.com/chipfoundry/CF_SRAM_1024x32/blob/ef0c3dd00822e27fdaeb42678aaed7fcd137c70c/lef/CF_SRAM_1024x32.lef#L33). Check the vendor terms before using that IP. Both generated blocks are original pinless rectangles.
* The placement policy reserves a 20 µm border and two perpendicular 40 µm corridors for power distribution. Each macro gets 8 µm of horizontal clearance on **each** side and 10 µm above and below. Adjacent macros then have at least 16 µm or 20 µm between them.
* The script divides the banks between four quadrants, stacks shelves from the outside in and cuts 0.46 × 2.72 µm row sites around the reserved rectangles. Fragments shorter than 24 sites are discarded. A failed shelf placement only rejects that arrangement.

| ROM / SRAM | Halo per side X / Y (µm) | Macro area (mm²) | Potential rows (mm²) | Cells at 65% (mm²) |
|---|---|---|---|---|
| 72 / 8 | 8 / 10 | 5.625 | 3.069 | 1.995 |
| 70 / 7 | 8 / 10 | 5.376 | 3.352 | 2.179 |
| 72 / 8 | 12 / 16 | 5.625 | 2.626 | 1.707 |

`memory_ok` follows the separate limits in `budget.py`. `logic_capacity_ok` compares a supplied mapped cell area with the chosen occupancy and stays null without one. The 65% factor and clearances are adjustable planning assumptions.

There are zero signal or supply terminals in these generated files. A physical feasibility claim still needs the actual macro views, mapped logic including bank selection and control, pin access, detailed routing, timing and power-grid checks. The cross in the drawing reserves space for power straps. It carries no modeled current.
