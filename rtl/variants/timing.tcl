# Isolated screening only, typical process and ideal clocks.
set top $::env(TOP)
read_liberty $::env(LIB)
read_verilog $top.v
link_design $top
create_clock -name clock -period 25 [get_ports clk]
switch $top {
    nf_trit_x32 {set names {valid packed_trits*}}
    nf_shift_pair {set names {valid state_in* writes* shift*}}
    nf_serial_w2 {set names {reset valid msb lsb first_word last_word packed_weights* plane*}}
}
set_input_delay 2.0 -clock clock [get_ports $names]
set_input_transition 0.15 [get_ports $names]
set_output_delay 2.0 -clock clock [all_outputs]
set_load 0.01 [all_outputs]
check_setup
report_checks -path_delay max -digits 4
report_checks -path_delay min -digits 4
exit
