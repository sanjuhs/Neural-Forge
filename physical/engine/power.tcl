# One synthetic 25 ns gate trace, including reset, bubbles and pipeline drain.
read_liberty pdk/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db routed.odb
read_spef routed.spef
source constraints.tcl
set_propagated_clock [all_clocks]
read_vcd -scope projection_tb/dut activity.vcd
report_power -digits 6 > power.rpt
