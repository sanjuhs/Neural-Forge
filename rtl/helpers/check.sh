#!/usr/bin/env bash
# Usage: [LIB=path.lib] [ROM=fixed.bin] bash check.sh BUILD_DIR
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:?Use check.sh BUILD_DIR}"
if [[ -n "${LIB:-}" ]]; then export LIB="$(realpath "$LIB")"; fi
args=()
if [[ -n "${ROM:-}" ]]; then args+=("$(realpath "$ROM")"); fi
cd "$1"
python3 "$src/vectors.py" "${args[@]}"
iverilog -g2012 -s check_tb -o rtl_sim "$src/helpers.sv" "$src/check_tb.sv"
vvp rtl_sim | tee rtl.log
if [[ -z "${LIB:-}" ]]; then exit 0; fi
bash "$src/map.sh"
iverilog -g2012 -s check_tb -o gate_sim cells.v nf_mul32x18.v nf_attention.v nf_helper.v nf_attention_post.v "$src/check_tb.sv"
vvp gate_sim | tee gates.log
python3 "$src/report.py"
