read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db grt.odb
source constraints.tcl
set_propagated_clock [all_clocks]
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
detailed_route -output_drc drc.rpt -output_guide_coverage guide.rpt -verbose 1
if {![design_is_routed -verbose]} {error "unrouted connections"}
filler_placement {sky130_fd_sc_hd__fill_8 sky130_fd_sc_hd__fill_4 sky130_fd_sc_hd__fill_2 sky130_fd_sc_hd__fill_1}
global_connect
report_design_area
puts "All signal nets routed"
check_placement -verbose
write_abstract_lef projection.lef
write_verilog -sort -remove_cells {sky130_fd_sc_hd__fill_* sky130_fd_sc_hd__tapvpwrvgnd_1 sky130_fd_sc_hd__diode_2} routed.v
write_db routed.odb
write_def routed.def
check_antennas -report_file antenna.rpt
check_power_grid -net VDD
check_power_grid -net VSS
puts "Routing completed"
