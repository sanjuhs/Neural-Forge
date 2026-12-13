read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
if {[file exists resized.odb]} {
    read_db resized.odb
} else {
    read_db before.odb
}
source constraints.tcl
source pdk/setRC.tcl
set_propagated_clock [all_clocks]
set_global_routing_layer_adjustment met1-met5 0.2
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
repair_antennas sky130_fd_sc_hd__diode_2 -iterations 3 -ratio_margin 40
global_connect
check_placement -verbose
report_design_area
write_db grt.odb
check_antennas -report_file pre.rpt
