#!/usr/bin/env bash
# Fork a baseline placement after clock tree synthesis and global routing.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
road="${OPENROAD:-openroad}"
baseline="$(realpath "${1:?Use eco.sh BASELINE_DIR NEW_BUILD_DIR after corners.sh}")"
mkdir -p "$(dirname "${2:?Supply a new build directory}")"
mkdir "$2"
cd "$2"
cp "$baseline"/{before.odb,place.log,orfs.commit,mapped.v,mapping.json,constraints.tcl,vectors.txt,cells.v} .
cp -r "$baseline/pdk" .
cp "$baseline"/corners/sky130_fd_sc_hd__ss_100C_1v60.lib slow.lib
echo '5cf7ead9fe9eac51ce20618831f837e1904dbdb6f122d8f5805fa23275534eb2  slow.lib' | sha256sum -c -
python3 "$src/evidence.py" --inputs-only
for phase in eco repair; do
    "$road" -no_init -threads 1 -exit "$src/$phase.tcl" 2>&1 | tee "$phase.log"
done
if [[ "${SCREEN_ONLY:-0}" == 1 ]]; then
    "$road" -no_init -threads 1 -exit "$src/guide.tcl" 2>&1 | tee timing.log
else
    bash "$src/measure.sh" "$PWD"
fi
CORNER_CACHE="$baseline/corners" bash "$src/corners.sh" "$PWD"
