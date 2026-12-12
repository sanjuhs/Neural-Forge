#!/usr/bin/env bash
# Pass a scratch directory. Set LIB to the pinned .lib path for mapping.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:?Use check.sh BUILD_DIR}"
if [[ -n "${LIB:-}" ]]; then export LIB="$(realpath "$LIB")"; fi
cd "$1"
python3 "$src/vectors.py" vectors.txt
iverilog -g2012 -s projection_tb -o rtl_sim "$src/projection.sv" "$src/projection_tb.sv"
vvp rtl_sim | tee rtl.log
if [[ -z "${LIB:-}" ]]; then exit 0; fi
echo "ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9  $LIB" | sha256sum -c -
# Keep special power-domain isolation cells out of ordinary logic.
exclude="$(awk -F'"' '/^    cell \("sky130_fd_sc_hd__lpflow/ {printf "-dont_use %s ",$2}' "$LIB")"
printf 'set_driving_cell sky130_fd_sc_hd__buf_2\nset_load 10.0\n' > io.constr
yosys -Q -T -p "
    read_verilog -sv \"$src/projection.sv\"
    synth -top nf_projection -noabc
    dfflibmap -liberty \"$LIB\"
    abc -liberty \"$LIB\" $exclude -constr io.constr -D 25000
    clean
    stat -liberty \"$LIB\"
    write_verilog -noattr mapped.v
" > map.log
grep -E 'Chip area|of which used' map.log
yosys -Q -T -p "
    read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch \"$LIB\"
    write_verilog -noattr cells.v
" > cells.log
iverilog -g2012 -s projection_tb -o gate_sim cells.v mapped.v "$src/projection_tb.sv"
vvp gate_sim | tee gates.log
sta -no_init -exit "$src/timing.tcl" > sta.log 2>&1
if grep -Ei 'Error:|unconstrained|missing set_input_delay' sta.log; then exit 1; fi
grep -F 'slack (' sta.log
python3 "$src/evidence.py"
