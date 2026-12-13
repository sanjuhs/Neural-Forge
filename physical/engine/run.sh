#!/usr/bin/env bash
# Build in a new scratch directory. Optionally reuse a completed rtl/check.sh run.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
rtl="$(realpath "$src/../../rtl")"
mkdir -p "$(dirname "${1:?Use run.sh NEW_BUILD_DIR [MAPPED_DIR]}")"
mkdir "$1"
if [[ -n "${2:-}" ]]; then mapped="$(realpath "$2")"; fi
cd "$1"
python3 -c 'import klayout.db, klayout.rdb, pya'
road="${OPENROAD:-openroad}"
"$road" -version
rev=26f18dd9805d73d3cf9a69052d34e8f5e834a467
base="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$rev/flow"
mkdir pdk
while read -r hash path; do
    asset="pdk/${path##*/}"
    if [[ -n "${PDK_CACHE:-}" ]]; then
        cp "$PDK_CACHE/${asset##*/}" "$asset"
    else
        curl -fLsS --retry 3 "$base/$path" -o "$asset"
    fi
    echo "$hash  $asset" | sha256sum -c -
done < "$src/sources.sha256"
echo "$rev" > orfs.commit

if [[ -z "${mapped:-}" ]]; then
    mapped="$PWD/mapping"
    LIB=pdk/sky130_fd_sc_hd__tt_025C_1v80.lib bash "$rtl/check.sh" "$mapped"
fi
cp "$mapped"/{mapped.v,vectors.txt,cells.v} .
cp "$mapped/evidence.json" mapping.json
python3 "$src/evidence.py" --inputs-only
cp "$src/constraints.tcl" .
for phase in place repair; do
    "$road" -no_init -threads 1 -exit "$src/$phase.tcl" 2>&1 | tee "$phase.log"
done
bash "$src/measure.sh" "$PWD"
