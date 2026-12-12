`timescale 1ns/1ps
module projection_tb;
    reg clk;
    reg [8:0] flags;
    wire reset, valid, w4, first_word, last_word;
    wire [3:0] row;
    assign {reset,valid,w4,first_word,last_word,row} = flags;
    reg [31:0] packed_weights;
    reg [255:0] activations;
    wire result_valid, result_w4;
    wire [3:0] result_row;
    wire signed [31:0] result;
    reg [37:0] expected;
    integer fd, fields, cycles, outputs;
    nf_projection dut(.*);
    initial begin
        clk = 0;
        cycles = 0;
        outputs = 0;
        fd = $fopen("vectors.txt","r");
        if (!fd) $fatal(1,"missing vectors");
        while (!$feof(fd)) begin
            fields = $fscanf(fd,"%h %h %h %h\n",flags,packed_weights,activations,expected);
            if (fields != 4) $fatal(1,"malformed input");
            #12 clk=1;
            #1;
            if (result_valid !== expected[37] ||
                    (result_valid && {result_w4,result_row,result} !== expected[36:0]))
                $fatal(1,"cycle %0d: expected %h, got %h",cycles,expected,
                       {result_valid,result_w4,result_row,result});
            outputs = outputs + result_valid;
            cycles = cycles + 1;
            #12 clk=0;
        end
        if (outputs == 0) $fatal(1,"empty test");
        $display("PASS %0d cycles and %0d row completions",cycles,outputs);
        $finish;
    end
endmodule
