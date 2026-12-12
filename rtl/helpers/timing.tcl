# Same single-corner screen as the projection tile.
set top $::env(TOP)
read_liberty $::env(LIB)
read_verilog $top.v
link_design $top
create_clock -name clock -period 25 [get_ports clk]
if {$top == "nf_mul32x18"} {
    set names {reset valid a* b*}
} elseif {$top == "nf_helper"} {
    set names {reset valid a* b* norm_start value* divisor* reciprocal*}
} elseif {$top == "nf_attention_post"} {
    set names {reset valid op* head* read_head* first product* lut_word*}
} else {
    set names {reset valid op* pair_index* slot* query_pair* codes* alpha* first read_sum channel*}
}
set_input_delay 2.0 -clock clock [get_ports $names]
set_input_transition 0.15 [get_ports $names]
set_output_delay 2.0 -clock clock [all_outputs]
set_load 0.01 [all_outputs]
check_setup
report_checks -path_delay max -digits 4
report_checks -path_delay min -digits 4
exit
