#!/usr/bin/env bash
# Use an existing global-routing checkpoint. Keep a separate build directory
# if you want to retain the guide receipts when starting detailed routing.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
rtl="$(realpath "$src/../../rtl")"
road="${OPENROAD:-openroad}"
cd "${1:?Use measure.sh DIRECTORY_WITH_GRT_DATABASE}"
if [[ "${DETAILED:-0}" == 1 ]]; then
    name=routed; power=power; record=evidence
    "$road" -no_init -threads 2 -exit "$src/route.tcl" 2>&1 | tee route.log
    "$road" -no_init -threads 1 -exit "$src/extract.tcl" 2>&1 | tee extract.log
else
    name=placed; power=guide_power; record=guides
    "$road" -no_init -threads 1 -exit "$src/guide.tcl" 2>&1 | tee timing.log
fi

# Configure ORFS's KLayout technology to load both pinned LEFs.
sed 's@<lef-files>merged.lef</lef-files>@<lef-files>pdk/sky130_fd_sc_hd.tlef</lef-files><lef-files>pdk/sky130_fd_sc_hd_merged.lef</lef-files>@' \
    pdk/sky130hd.lyt > engine.lyt
python3 pdk/def2stream.py --tech-file engine.lyt --design-name nf_projection \
    --in-def "$name.def" --in-files pdk/sky130_fd_sc_hd.gds --out-file "$name.gds" | tee stream.log
if [[ "$name" == routed ]]; then
    python3 pdk/klayout_drc.py --deck pdk/sky130hd_drc.py --in-gds routed.gds \
        --report-file routed.lyrdb | tee klayout.log
fi

# Functional gate replay and trace-specific switching estimate.
iverilog -g2012 -s projection_tb -s monitor -o replay cells.v "$name.v" "$rtl/projection_tb.sv" "$src/monitor.sv"
vvp replay | tee replay.log
"$road" -no_init -threads 1 -exit "$src/$power.tcl" 2>&1 | tee power.log
python3 "$src/render.py" "$name.gds"
build="$PWD"
(cd "$src/../.." && python3 -m physical.engine.top "$build")
python3 "$src/$record.py"
