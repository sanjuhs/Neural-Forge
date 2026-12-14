#!/usr/bin/env bash
# Synthetic checks are self-contained. DEV adds two frozen D82 replays.
# LIB additionally maps the hardware and replays all cases on the gate netlist.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
build="${1:?Use bash lab/rtl/check.sh BUILD_DIR}"
mkdir -p "$build"
cases=(agecopy agecount)
args=()
if [[ -n "${DEV:-}" ]]; then
    cases+=(d4 d5)
    args=(--dev "$(realpath "$DEV")" --controls "$(realpath "${CONTROLS:-$src/../../results/diversity/controls}")")
fi
if [[ -n "${LIB:-}" ]]; then export LIB="$(realpath "$LIB")"; fi
cd "$build"
g++ -std=c++20 -O2 -Wall -Wextra -Werror "$src/oracle.cpp" -o oracle
if [[ -n "${DEV:-}" ]]; then
    g++ -std=c++20 -O3 "$src/../../fixed/decoder.cpp" -o decoder
fi
python3 "$src/vectors.py" "${args[@]}"
iverilog -g2012 -Wall -s bench -o rtl "$src/faststate.sv" "$src/bench.sv"

replay() {
    local stage=$1 name steps pid failed=0
    local pids=()
    for name in "${cases[@]}"; do
        steps=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["steps"])' "$name/vectors.json")
        (
            cd "$name"
            vvp "../$stage" "+n=$steps" | tee "$stage.log" | sed -u "s/^/[$stage $name] /"
        ) &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    return "$failed"
}

replay rtl
if [[ -n "${LIB:-}" ]]; then
    bash "$src/map.sh"
    replay gate
fi
python3 "$src/report.py" "${cases[@]}"
