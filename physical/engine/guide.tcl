if {[file exists pvt.lib]} {
    read_liberty pvt.lib
    read_db ../../grt.odb
    source ../../pdk/setRC.tcl
} else {
    read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
    read_db grt.odb
    source pdk/setRC.tcl
}
source constraints.tcl
set_propagated_clock [all_clocks]
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
estimate_parasitics -global_routing
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_tns -digits 4
report_clock_skew -setup -digits 4
report_clock_skew -hold -digits 4
report_parasitic_annotation -report_unannotated > annotation.rpt
report_checks -path_delay max -digits 4 -format full_clock_expanded > sta-setup.rpt
report_checks -path_delay min -digits 4 -format full_clock_expanded > sta-hold.rpt
report_check_types -max_slew -max_capacitance -max_fanout -violators > electrical.rpt
if {![file exists pvt.lib]} {
    write_guides repaired.guide
    filler_placement {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}
    global_connect
    check_placement -verbose
    check_power_grid -net VDD
    check_power_grid -net VSS
    report_design_area
    write_abstract_lef projection.lef
    write_verilog -sort -remove_cells {sky130_fd_sc_hd__fill_* sky130_fd_sc_hd__tapvpwrvgnd_1 sky130_fd_sc_hd__diode_2} placed.v
    write_def placed.def
}
set_input_delay -clock clock -min 0.0 $data_inputs
report_checks -from $data_inputs -path_delay min -digits 4 -format full_clock_expanded > input-zero.rpt
puts "Guide analysis complete"
