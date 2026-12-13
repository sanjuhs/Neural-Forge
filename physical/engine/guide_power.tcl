read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db grt.odb
source pdk/setRC.tcl
source constraints.tcl
set_propagated_clock [all_clocks]
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5
estimate_parasitics -global_routing
read_vcd -scope projection_tb/dut activity.vcd
report_power -digits 6 > power.rpt
