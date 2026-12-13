# One projection engine in an on-chip 400 x 400 micron block.
read_lef pdk/sky130_fd_sc_hd.tlef
read_lef pdk/sky130_fd_sc_hd_merged.lef
read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_verilog mapped.v
link_design nf_projection
source constraints.tcl
set_dont_use {sky130_fd_sc_hd__lpflow_* sky130_fd_sc_hd__probe*}
set ::env(TAP_CELL_NAME) sky130_fd_sc_hd__tapvpwrvgnd_1
initialize_floorplan -site unithd -die_area {0 0 400 400} -core_area {12 12 388 388}
source pdk/make_tracks.tcl
source pdk/setRC.tcl
source pdk/tapcell.tcl
source pdk/global_connect.tcl
global_connect
source pdk/pdn.tcl
pdngen
set_global_routing_layer_adjustment met1-met5 0.2
set_routing_layers -clock met3-met5
set_routing_layers -signal met1-met5

# Two passes let the clustered logic guide the boundary pin locations.
global_placement -skip_io -density 0.60
place_pins -hor_layers met3 -ver_layers met2
global_placement -density 0.60
estimate_parasitics -placement
repair_design -slew_margin 10 -cap_margin 10
detailed_placement
check_placement -verbose
clock_tree_synthesis -root_buf sky130_fd_sc_hd__clkbuf_16 \
    -buf_list {sky130_fd_sc_hd__clkbuf_4 sky130_fd_sc_hd__clkbuf_8 sky130_fd_sc_hd__clkbuf_16} \
    -sink_clustering_enable
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup
repair_timing -hold -hold_margin 0.10
detailed_placement
global_connect
check_placement -verbose
report_cts
report_design_area
global_route -guide_file routes.guide -congestion_iterations 50 -verbose
estimate_parasitics -global_routing
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
write_db before.odb
