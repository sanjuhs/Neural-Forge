# Isolated controller datapath, no clock tree or wire parasitics.
read_liberty $::env(LIB)
read_verilog mapped.v
link_design nf_faststate
create_clock -name clock -period 25 [get_ports clk]
set inputs [get_ports {reset start token* expected_context* ram_rdata* rom_rdata*}]
set_input_delay 2.0 -clock clock $inputs
set_input_transition 0.15 $inputs
set_output_delay 2.0 -clock clock [all_outputs]
set_load 0.01 [all_outputs]
check_setup
report_checks -path_delay max -digits 4
report_checks -path_delay min -digits 4
exit
