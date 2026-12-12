# Isolated typical-corner, ideal-clock delay estimate. No extracted wires.
read_liberty $::env(LIB)
read_verilog mapped.v
link_design nf_projection
create_clock -name clock -period 25 [get_ports clk]
set data_inputs [get_ports {reset valid w4 first_word last_word row* packed_weights* activations*}]
set_input_delay 2.0 -clock clock $data_inputs
set_input_transition 0.15 $data_inputs
set_output_delay 2.0 -clock clock [all_outputs]
set_load 0.01 [all_outputs]
check_setup
report_checks -path_delay max -digits 4
report_checks -path_delay min -digits 4
exit
