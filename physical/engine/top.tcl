read_lef pdk/sky130_fd_sc_hd.tlef
read_lef top/abstract.lef
read_lef projection.lef
read_def top/outline.def
check_placement -verbose
set fd [open top/bounds.txt w]
foreach inst [[ord::get_db_block] getInsts] {
    set b [$inst getBBox]
    puts $fd "[$inst getName] [llength [$inst getITerms]] [$b xMin] [$b yMin] [$b xMax] [$b yMax]"
}
close $fd
