`timescale 1ns/1ps
module check_tb;
    reg clk;
    reg [31:0] packed_trits;
    reg [43:0] trit_expected;
    reg [31:0] state_in, state_expected;
    reg [17:0] writes;
    reg [2:0] shift;
    reg [5:0] flags;
    reg [31:0] packed_weights;
    reg [15:0] plane;
    reg [32:0] dot_expected;
    wire reset, valid, msb, lsb, first_word, last_word;
    assign {reset,valid,msb,lsb,first_word,last_word} = flags;

    wire trit_valid, ema_valid, result_valid;
    wire [39:0] weights;
    wire [3:0] invalid;
    wire [31:0] history, state_out;
    wire signed [31:0] result;
    nf_trit_x32 trit_dut(.out_valid(trit_valid), .*);
    nf_shift_pair ema_dut(.out_valid(ema_valid), .*);
    nf_serial_w2 serial_dut(.*);

    integer fd, fields, cycles, words, dots;
    initial begin
        clk = 0;
        cycles = 0;
        words = 0;
        dots = 0;
        fd = $fopen("vectors.txt","r");
        if (!fd) $fatal(1,"missing vectors");
        while (!$feof(fd)) begin
            fields = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h\n",
                             packed_trits, trit_expected, state_in, writes, shift,
                             state_expected, flags, packed_weights, plane, dot_expected);
            if (fields != 10) $fatal(1,"malformed vector");
            #12 clk=1;
            #1;
            if (trit_valid !== valid || (valid && {invalid,weights} !== trit_expected))
                $fatal(1,"cycle %0d trit %h expected %h got %h",
                       cycles, packed_trits, trit_expected, {invalid,weights});
            if (ema_valid !== valid ||
                    (valid && (history !== state_in || state_out !== state_expected)))
                $fatal(1,"cycle %0d EMA %h/%h k=%0d expected %h got %h",
                       cycles, state_in, writes, shift, state_expected, state_out);
            if (result_valid !== dot_expected[32] ||
                    (result_valid && result !== dot_expected[31:0]))
                $fatal(1,"cycle %0d serial expected %h got %h",cycles,dot_expected,
                       {result_valid,result});
            words = words + valid;
            dots = dots + result_valid;
            cycles = cycles + 1;
            #12 clk=0;
        end
        if (words < 256 || dots == 0) $fatal(1,"insufficient vectors");
        $display("PASS %0d cycles, %0d trit words and EMA pairs, %0d W2 sums",cycles,words,dots);
        $finish;
    end
endmodule
