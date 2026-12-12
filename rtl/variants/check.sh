#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:?Use check.sh BUILD_DIR}"
if [[ -n "${LIB:-}" ]]; then export LIB="$(realpath "$LIB")"; fi
cd "$1"
python3 "$src/vectors.py"
iverilog -g2012 -s check_tb -o rtl_sim "$src/variants.sv" "$src/check_tb.sv"
vvp rtl_sim | tee rtl.log
if [[ -z "${LIB:-}" ]]; then exit 0; fi
echo "ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9  $LIB" | sha256sum -c -
yosys -Q -T -p "
    read_verilog -sv \"$src/variants.sv\" \"$src/shift_proof.sv\"
    prep -top shift_proof -flatten
    sat -seq 2 -prove-skip 1 -prove exact 1 -verify -show-inputs -show-outputs
" > shift_proof.log
grep -F 'SAT proof finished - no model found: SUCCESS!' shift_proof.log
exclude="$(awk -F'"' '/^    cell \("sky130_fd_sc_hd__lpflow/ {printf "-dont_use %s ",$2}' "$LIB")"
printf 'set_driving_cell sky130_fd_sc_hd__buf_2\nset_load 10.0\n' > io.constr
tops=(nf_trit_x32 nf_shift_pair nf_serial_w2)
for TOP in "${tops[@]}"; do
    export TOP
    yosys -Q -T -p "
        read_verilog -sv \"$src/variants.sv\"
        synth -top $TOP -noabc
        dfflibmap -liberty \"$LIB\"
        abc -liberty \"$LIB\" $exclude -constr io.constr -D 25000
        clean
        stat -liberty \"$LIB\"
        clean -purge
        write_verilog -noattr $TOP.v
    " > "$TOP.map"
    grep -E 'Chip area|of which used' "$TOP.map"
    sta -no_init -exit "$src/timing.tcl" > "$TOP.sta" 2>&1
    if grep -Ei 'Error:|unconstrained|missing set_input_delay' "$TOP.sta"; then exit 1; fi
    grep -F 'slack (' "$TOP.sta"
done
yosys -Q -T -p "
    read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch \"$LIB\"
    write_verilog -noattr cells.v
" > cells.log
iverilog -g2012 -s check_tb -o gate_sim cells.v "${tops[@]/%/.v}" "$src/check_tb.sv"
vvp gate_sim | tee gates.log
python3 "$src/report.py"
