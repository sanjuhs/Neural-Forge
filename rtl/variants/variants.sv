// Four independent radix-3 bytes. The least significant trit comes first.
// Digit 0,1,2 means -1,0,+1. Each output lane is signed two-bit.
// Reserved input bytes set a flag and decode to five zeros.
module nf_trit_x32 (
    input wire clk, valid,
    input wire [31:0] packed_trits,
    output reg out_valid,
    output reg [39:0] weights,
    output reg [3:0] invalid
);
    // Elaboration-time constants only. No divider on the datapath.
    function automatic [10:0] decode_constant(input integer code);
        integer i;
        begin
            decode_constant = 11'b0;
            if (code >= 243)
                decode_constant[10] = 1'b1;
            else
                for (i=0; i<5; i=i+1)
                    decode_constant[2*i+:2] = ((code / (3**i)) % 3) - 1;
        end
    endfunction

    wire [10:0] lut [0:255];
    genvar i;
    generate
        for (i=0; i<256; i=i+1) begin: entries
            assign lut[i] = decode_constant(i);
        end
        for (i=0; i<4; i=i+1) begin: lanes
            always @(posedge clk)
                {invalid[i], weights[i*10+:10]} <= lut[packed_trits[i*8+:8]];
        end
    endgenerate
    always @(posedge clk) out_valid <= valid;
endmodule


// Two adjacent int16 channels, one 32-bit state word. k is shared by the
// pair. Ignore the gated read until out_valid. Use the old state as history.
module nf_shift_pair (
    input wire clk, valid,
    input wire [31:0] state_in,
    input wire [17:0] writes,
    input wire [2:0] shift,
    output reg out_valid,
    output reg [31:0] history,
    output reg [31:0] state_out
);
    function automatic signed [15:0] update(
        input signed [15:0] state,
        input signed [8:0] value,
        input [2:0] k
    );
        reg signed [16:0] ext, leak;
        reg [16:0] magnitude, rounded;
        begin
            ext = state;
            magnitude = ext[16] ? -ext : ext;
            // Sign-symmetric round-to-nearest with ties away from zero.
            rounded = (magnitude + ((17'd1 << k) >> 1)) >> k;
            leak = ext[16] ? -rounded : rounded;
            update = ext - leak + value;
        end
    endfunction

    always @(posedge clk) begin
        out_valid <= valid;
        history <= state_in;
        state_out[15:0] <= update(state_in[15:0], writes[8:0], shift);
        state_out[31:16] <= update(state_in[31:16], writes[17:9], shift);
    end
endmodule


// Signed input bit-planes for 16 columns at a time, MSB first.
// Latch a 32-bit W2 word on msb. On lsb, sample first_word and last_word.
// One in-flight output row. The W2 row-scale / 2 is applied externally.
module nf_serial_w2 (
    input wire clk, reset, valid, msb, lsb, first_word, last_word,
    input wire [31:0] packed_weights,
    input wire [15:0] plane,
    output reg result_valid,
    output reg signed [31:0] result
);
    reg [31:0] held;
    wire [31:0] w = msb ? packed_weights : held;
    wire signed [6:0] codes [0:15];
    wire signed [6:0] pairs [0:7];
    wire signed [6:0] quads [0:3];
    wire signed [6:0] halves [0:1];
    genvar i;
    generate
        for (i=0; i<16; i=i+1) begin: terms
            assign codes[i] = plane[i] ? ({4'b0,w[2*i+:2],1'b0} - 7'd3) : 7'd0;
        end
        for (i=0; i<8; i=i+1) begin: level1
            assign pairs[i] = codes[2*i] + codes[2*i+1];
        end
        for (i=0; i<4; i=i+1) begin: level2
            assign quads[i] = pairs[2*i] + pairs[2*i+1];
        end
        for (i=0; i<2; i=i+1) begin: level3
            assign halves[i] = quads[2*i] + quads[2*i+1];
        end
    endgenerate
    wire signed [6:0] bit_sum = halves[0] + halves[1];
    reg signed [21:0] partial;
    reg commit, start_row, end_row;
    always @(posedge clk) begin
        if (reset) begin
            commit <= 0;
            result_valid <= 0;
        end else begin
            commit <= valid && lsb;
            result_valid <= commit && end_row;
            if (valid) begin
                if (msb) held <= packed_weights;
                // The sign bit has negative place value.
                partial <= msb ? -bit_sum : (partial <<< 1) + bit_sum;
                start_row <= first_word;
                end_row <= last_word;
            end
            if (commit) result <= (start_row ? 32'sd0 : result) + partial;
        end
    end
endmodule
