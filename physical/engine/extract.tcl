# Run once on the ORFS library for extraction. Optional standalone cell
# corners reuse that same SPEF and their own Liberty without repeating RCX.
if {[file exists pvt.lib]} {
    read_liberty pvt.lib
    read_db ../../routed.odb
    read_spef ../../routed.spef
} else {
    read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
    read_db routed.odb
    define_process_corner -ext_model_index 0 X
    extract_parasitics -ext_model_file pdk/rcx_patterns.rules
    write_spef routed.spef
    read_spef routed.spef
}
source constraints.tcl
set_propagated_clock [all_clocks]
report_parasitic_annotation -report_unannotated > annotation.rpt
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_tns -digits 4
report_clock_skew -setup -digits 4
report_clock_skew -hold -digits 4
report_checks -path_delay max -digits 4 -format full_clock_expanded > sta-setup.rpt
report_checks -path_delay min -digits 4 -format full_clock_expanded > sta-hold.rpt
report_check_types -max_slew -max_capacitance -max_fanout -violators > electrical.rpt
report_design_area
# Separate boundary sensitivity, only after the primary reports. An upstream
# source launching at the same clock edge may not provide 2 ns of minimum delay.
set_input_delay -clock clock -min 0.0 $data_inputs
report_checks -from $data_inputs -path_delay min -digits 4 -format full_clock_expanded > input-zero.rpt
puts "Extracted analysis complete"
