# Isolated on-chip block at 40 MHz. Liberty uses ns and pF.
create_clock -name clock -period 25 [get_ports clk]
set data_inputs [get_ports {reset valid w4 first_word last_word row* packed_weights* activations*}]
if {[llength $data_inputs] != 297 || [llength [all_outputs]] != 38} {
    error "Check port constraints against projection.sv"
}
set_input_delay 2.0 -clock clock $data_inputs
set_input_transition 0.15 $data_inputs
set_output_delay 2.0 -clock clock [all_outputs]
set_load 0.01 [all_outputs]
set_clock_uncertainty -setup 0.25 [get_clocks clock]
set_clock_uncertainty -hold 0.05 [get_clocks clock]
check_setup -verbose > constraints.rpt
