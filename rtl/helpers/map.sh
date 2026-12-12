#!/usr/bin/env bash
# Run in a build directory. LIB is the pinned absolute library path.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
echo "ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9  $LIB" | sha256sum -c -
exclude="$(awk -F'"' '/^    cell \("sky130_fd_sc_hd__lpflow/ {printf "-dont_use %s ",$2}' "$LIB")"
for TOP in nf_mul32x18 nf_attention nf_helper nf_attention_post; do
    export TOP
    yosys -Q -T -p "
        read_liberty -lib -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch \"$LIB\"
        read_verilog -sv \"$src/helpers.sv\"
        synth -flatten -top $TOP -noabc
        dfflibmap -liberty \"$LIB\"
        abc -liberty \"$LIB\" $exclude -D 25000
        clean
        delete t:\$scopeinfo
        write_json $TOP.raw.json
    " > "$TOP.synth"
    python3 "$src/fanout.py" "$TOP"
    yosys -Q -T -p "
        read_json $TOP.tree.json
        hierarchy -top $TOP
        stat -liberty \"$LIB\"
        splitnets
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
