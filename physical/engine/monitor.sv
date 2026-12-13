`timescale 1ns/1ps
module monitor;
    initial begin
        $dumpfile("activity.vcd");
        $dumpvars(2, projection_tb.dut);
    end
endmodule
