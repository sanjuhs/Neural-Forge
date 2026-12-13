read_liberty slow.lib
read_db before.odb
source constraints.tcl
set_input_delay -clock clock -min 0.0 $data_inputs
set_propagated_clock [all_clocks]
source pdk/setRC.tcl
set_dont_use {sky130_fd_sc_hd__lpflow_* sky130_fd_sc_hd__probe*}
estimate_parasitics -placement
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
repair_design -slew_margin 15 -cap_margin 15
detailed_placement
estimate_parasitics -placement
set margin 0.40
if {[info exists ::env(HOLD_NS)]} {set margin $::env(HOLD_NS)}
puts "Hold target: $margin ns"
repair_timing -hold -hold_margin $margin -max_buffer_percent 35
detailed_placement
global_connect
check_placement -verbose
report_design_area
estimate_parasitics -placement
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
set_global_routing_layer_adjustment met1-met5 0.2
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
global_route -guide_file routes.guide -congestion_iterations 50 -verbose
estimate_parasitics -global_routing
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_check_types -max_slew -max_capacitance -violators > elec0.rpt
write_db resized.odb
