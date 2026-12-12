// One x32 word per cycle. The low field pairs with activation 0.
// W2 sums use doubled signed levels (-3,-1,+1,+3). W4 sums use (-8..7).
// Weight scales, W2 division by two, and activation scales are external.
module nf_projection (
    input  wire clk, reset, valid, w4, first_word, last_word,
    input  wire [3:0] row,
    input  wire [31:0] packed_weights,
    input  wire [255:0] activations,
    output reg result_valid, result_w4,
    output reg [3:0] result_row,
    output reg signed [31:0] result
);
    // Both modes share sixteen 2-bit selectors. For W4, use two
    // selectors per activation: (high - 2)*4 + low.
    function automatic signed [19:0] term(
        input [1:0] code,
        input signed [15:0] x,
        input mode4, upper
    );
        reg signed [19:0] a, triple;
        begin
            a = {{4{x[15]}}, x};
            triple = a + (a <<< 1);
            if (!mode4) begin
                case (code)
                    0: term = -triple;
                    1: term = -a;
                    2: term = a;
                    3: term = triple;
                endcase
            end else if (upper) begin
                case (code)
                    0: term = -(a <<< 3);
                    1: term = -(a <<< 2);
                    2: term = 0;
                    3: term = a <<< 2;
                endcase
            end else begin
                case (code)
                    0: term = 0;
                    1: term = a;
                    2: term = a <<< 1;
                    3: term = triple;
                endcase
            end
        end
    endfunction

    reg signed [19:0] part [0:15];
    reg signed [20:0] pair_sum [0:7];
    reg signed [21:0] quad_sum [0:3];
    reg signed [22:0] half_sum [0:1];
    reg signed [23:0] dot;
    genvar i;
    generate
        for (i=0; i<16; i=i+1) begin: select
            wire [15:0] lane = w4 ? activations[(i/2)*16+:16] : activations[i*16+:16];
            always @(posedge clk)
                part[i] <= term(packed_weights[2*i+:2], lane, w4, i%2 != 0);
        end
        for (i=0; i<8; i=i+1) begin: pairs
            always @(posedge clk) pair_sum[i] <= part[2*i] + part[2*i+1];
        end
        for (i=0; i<4; i=i+1) begin: quads
            always @(posedge clk) quad_sum[i] <= pair_sum[2*i] + pair_sum[2*i+1];
        end
        for (i=0; i<2; i=i+1) begin: halves
            always @(posedge clk) half_sum[i] <= quad_sum[2*i] + quad_sum[2*i+1];
        end
    endgenerate
    always @(posedge clk) dot <= half_sum[0] + half_sum[1];

    // One half of a 32-row slab when two engines share input activations.
    // Flush tags on reset. A first_word must precede any update to its slot.
    reg [4:0] active;
    reg [6:0] tag [0:4];
    reg signed [31:0] accum [0:15];
    wire [3:0] slot = tag[4][3:0];
    wire signed [31:0] prev = tag[4][5] ? 32'sd0 : accum[slot];
    wire signed [31:0] total = prev + dot;
    integer j;
    always @(posedge clk) begin
        tag[0] <= {w4, first_word, last_word, row};
        for (j=1; j<5; j=j+1) tag[j] <= tag[j-1];
        if (reset) begin
            active <= 0;
            result_valid <= 0;
        end else begin
            active <= {active[3:0], valid};
            result_valid <= active[4] && tag[4][4];
            if (active[4]) begin
                accum[slot] <= total;
                result <= total;
                result_row <= slot;
                result_w4 <= tag[4][6];
            end
        end
    end
endmodule
