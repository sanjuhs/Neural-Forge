#!/usr/bin/env bash
# Run from a fresh scratch directory with LIB set to the pinned SKY130 HD file.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
echo "ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9  $LIB" | sha256sum -c -
exclude="$(awk -F'"' '/^    cell \("sky130_fd_sc_hd__lpflow/ {printf "-dont_use %s ",$2}' "$LIB")"
top=nf_memory
yosys -Q -T -p "
    read_liberty -lib -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch \"$LIB\"
    read_verilog -sv \"$src/memory.sv\"
    synth -flatten -top $top -noabc
    check -assert
    dfflibmap -liberty \"$LIB\"
    abc -liberty \"$LIB\" $exclude -D 25000
    clean
    delete t:\$scopeinfo
    write_json $top.raw.json
" > synth.log
python3 "$src/../../rtl/helpers/fanout.py" "$top"
yosys -Q -T -p "
    read_json $top.tree.json
    hierarchy -top $top
    stat -liberty \"$LIB\"
    splitnets
    clean -purge
    write_verilog -noattr mapped.v
" > map.log
grep -E 'Chip area|of which used' map.log
sta -no_init -exit "$src/timing.tcl" > sta.log 2>&1
if grep -Ei 'Error:|unconstrained|missing set_input_delay' sta.log; then exit 1; fi
grep -F 'slack (' sta.log
yosys -Q -T -p "
    read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch \"$LIB\"
    write_verilog -noattr cells.v
" > cells.log
iverilog -g2012 -s bench -o gate cells.v mapped.v "$src/bench.sv"
