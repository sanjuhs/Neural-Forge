// One signed product per clock. Operands accepted on edge E return at E+2.
// Zero extend unsigned 16-bit scales/peaks before driving the narrow operand.
module nf_mul32x18 (
    input wire clk, reset, valid,
    input wire signed [31:0] a,
    input wire signed [17:0] b,
    output reg result_valid,
    output reg signed [49:0] result
);
    // Split a into unsigned low and signed high 16-bit halves.
    // Split b analogously into 9-bit halves.
    wire signed [16:0] al = {1'b0,a[15:0]};
    wire signed [15:0] ah = a[31:16];
    wire signed [9:0] bl = {1'b0,b[8:0]};
    wire signed [8:0] bh = b[17:9];
    reg signed [26:0] ll;
    reg signed [25:0] lh, hl;
    reg signed [24:0] hh;
    reg signed [33:0] low, high;
    reg [1:0] active;
    always @(posedge clk) begin
        ll <= al*bl;
        lh <= al*bh;
        hl <= ah*bl;
        hh <= ah*bh;
        low  <= ll + (lh <<< 9);
        high <= hl + (hh <<< 9);
        result <= low + (high <<< 16);
        active <= reset ? 2'b0 : {active[0],valid};
        result_valid <= !reset && active[1];
    end
endmodule

// Four query heads x 16 channels sharing eight signed multipliers.
// slot={head,half}. Accept commands without stalls, inserting valid=0 for bubbles.
// LOAD writes one little-endian x32 query pair. QK takes two commands (0 then 1).
// For each PV half, issue LO then HI with identical slot, alpha and value codes.
// Assert first on HI for the first position. Reinitialize after reset via LOAD
// and first. Reads are synchronous and see the old sum on a write collision.
module nf_attention (
    input wire clk, reset, valid,
    input wire [1:0] op, pair_index,
    input wire [2:0] slot,
    input wire [31:0] query_pair,
    input wire [63:0] codes,
    input wire [30:0] alpha,
    input wire first,
    input wire read_sum,
    input wire [5:0] channel,
    output reg dot_valid,
    output reg [1:0] dot_head,
    output reg signed [27:0] dot,
    output reg sum_valid,
    output reg signed [47:0] sum
);
    localparam LOAD=2'd0, QK=2'd1, LO=2'd2, HI=2'd3;
    reg [127:0] queries [0:7];
    wire [127:0] q = queries[slot];
    // Balanced radix 65536. For 0 <= alpha <= 2^30 both limbs fit int16.
    // The carry into the upper limb matters when alpha[15] is set.
    wire signed [15:0] limb = op==HI ? {1'b0,alpha[30:16]} + alpha[15] : alpha[15:0];
    reg signed [15:0] operand [0:7];
    reg signed [7:0] code [0:7];
    reg signed [23:0] product [0:7], lower [0:7];
    reg signed [39:0] weighted [0:7];
    reg signed [24:0] pair_sum [0:3];
    reg signed [26:0] half_dot, saved;
    reg signed [47:0] values [0:63];
    reg [3:0] qk;
    reg [1:0] lo_part;
    reg [2:0] hi_part, start;
    reg [2:0] tag [0:3];
    integer i;
    always @(posedge clk) begin
        if (!reset && valid && op==LOAD)
            queries[slot][32*pair_index+:32] <= query_pair;
        tag[0] <= slot;
        for (i=1;i<4;i=i+1) tag[i] <= tag[i-1];
        start <= {start[1:0],first};
        qk <= reset ? 0 : {qk[2:0],valid && op==QK};
        lo_part <= reset ? 0 : {lo_part[0],valid && op==LO};
        hi_part <= reset ? 0 : {hi_part[1:0],valid && op==HI};
        dot_valid <= !reset && qk[3] && tag[3][0];
        dot_head <= tag[3][2:1];
        sum_valid <= !reset && read_sum;
        if (read_sum) sum <= values[channel];

        for (i=0;i<8;i=i+1) begin
            operand[i] <= op==QK ? q[16*i+:16] : limb;
            code[i] <= codes[8*i+:8];
            product[i] <= operand[i]*code[i];
            if (lo_part[1]) lower[i] <= product[i];
            weighted[i] <= (product[i] <<< 16) + lower[i];
            if (!reset && hi_part[2])
                values[{tag[2],i[2:0]}] <= weighted[i] +
                    (start[2] ? 48'sd0 : values[{tag[2],i[2:0]}]);
        end
        for (i=0;i<4;i=i+1) pair_sum[i] <= product[2*i] + product[2*i+1];
        half_dot <= (pair_sum[0]+pair_sum[1]) + (pair_sum[2]+pair_sum[3]);
        if (qk[3] && !tag[3][0]) saved <= half_dot;
        dot <= half_dot + saved;
    end
endmodule

// Share the 32x18 multiplier between independent signed products and exact
// rounded attention-value division. norm_start occupies edges E through E+10.
// The caller supplies d = 127*sum(exp) and reciprocal = floor(2^46/d).
module nf_helper (
    input wire clk, reset, valid,
    input wire signed [31:0] a,
    input wire signed [17:0] b,
    input wire norm_start,
    input wire signed [47:0] value,
    input wire [29:0] divisor,
    input wire [24:0] reciprocal,
    output wire norm_busy,
    output reg result_valid,
    output wire signed [49:0] result,
    output reg norm_valid,
    output reg signed [15:0] normalized
);
    reg [3:0] phase;
    assign norm_busy = phase != 0;
    wire accept = !norm_busy && norm_start;
    wire stream = !norm_busy && !norm_start && valid;
    wire negative = value[47];
    wire [45:0] magnitude = negative ? -value[45:0] : value[45:0];
    wire [45:0] biased = magnitude + ((divisor-negative)>>1);
    reg sign_bit;
    reg [45:0] n;
    reg [29:0] den;
    reg [24:0] inv;
    reg [53:0] acc;
    wire [15:0] quotient = acc[44:29]; // bounded by 32768 in the decoder
    reg signed [31:0] wide;
    reg signed [17:0] narrow;
    reg [1:0] direct;
    wire mul_valid;
    // Split each unsigned factor into low 17 bits and a high limb.
    // p00, p01, p10, p11 issue on consecutive edges E..E+3.
    always @* begin
        wide = a;
        narrow = b;
        if (accept) begin
            wide = {15'b0,biased[16:0]};
            narrow = {1'b0,reciprocal[16:0]};
        end else case (phase)
            1: begin wide = {15'b0,n[16:0]}; narrow = {10'b0,inv[24:17]}; end
            2: begin wide = {3'b0,n[45:17]}; narrow = {1'b0,inv[16:0]}; end
            3: begin wide = {3'b0,n[45:17]}; narrow = {10'b0,inv[24:17]}; end
            7: begin wide = {2'b0,den}; narrow = {2'b0,quotient}; end
            default: begin end
        endcase
    end
    nf_mul32x18 mul(.clk(clk), .reset(reset), .valid(stream || accept ||
        phase==1 || phase==2 || phase==3 || phase==7), .a(wide), .b(narrow),
        .result_valid(mul_valid), .result(result));
    // floor((p00 + 2^17*(p01+p10) + 2^34*p11)/2^46) can discard the
    // low 17 bits of p00 immediately. n<2^46 bounds the floor error by one.
    wire increment = n>=den && $unsigned(result)<=n-den;
    wire [15:0] corrected = quotient + increment;
    always @(posedge clk) begin
        direct <= reset ? 0 : {direct[0],stream};
        result_valid <= !reset && direct[1];
        norm_valid <= !reset && phase==10 && mul_valid;
        if (reset || phase==10) phase <= 0;
        else if (accept || norm_busy) phase <= phase + 1'b1;
        if (accept) begin
            n <= biased;
            den <= divisor;
            inv <= reciprocal;
            sign_bit <= negative;
        end
        case (phase)
            3: acc <= $unsigned(result) >> 17;
            4,5: acc <= acc + $unsigned(result);
            6: acc <= acc + ($unsigned(result) << 17);
            10: normalized <= sign_bit ? -corrected : (corrected[15] ? 16'h7fff : corrected);
            default: begin end
        endcase
    end
endmodule

// Consumer for the shared helper. Score in one edge. Exp takes an x32
// synchronous lookup then a rounded variable shift. Alpha bypasses to the
// first LO command and is retained for the other three commands of a head.
// Coefficients for mass normalization are positive and include the 127 factor.
module nf_attention_post (
    input wire clk, reset, valid,
    input wire [1:0] op, head, read_head,
    input wire first,
    input wire signed [49:0] product,
    input wire [31:0] lut_word,
    output reg lut_read,
    output reg [5:0] lut_addr,
    output reg score_valid,
    output reg signed [15:0] score,
    output reg mass_valid,
    output reg [30:0] mass,
    output wire [15:0] weight,
    output wire [29:0] denominator,
    output wire [30:0] alpha
);
    localparam SCORE=0, EXP_ATTN=1, EXP_OUT=2, ALPHA=3;
    wire signed [57:0] x = {{8{product[49]}},product};
    wire signed [57:0] biased = x + (x <<< 7) + 58'sd134217728;
    wire signed [29:0] rounded = biased[57:28];

    // For exponentials, product = delta*47274 and 0 <= delta <= 65535.
    wire [32:0] p = {1'b0,product[31:0]};
    wire [15:0] u = op==EXP_OUT ? (p+65536)>>17 : (p+32768)>>16;
    reg pending;
    reg [1:0] high, output_mode, init_sum;
    reg [1:0] head0, head1;
    reg [8:0] shift0, shift1;
    wire [15:0] entry = high[1] ? lut_word[31:16] : lut_word[15:0];
    wire [30:0] top = output_mode[1] ? {entry,15'b0} : {15'b0,entry};
    wire [31:0] aligned = {top,1'b0} >> shift1[4:0];
    wire [30:0] exponential = |shift1[8:5] ? 31'd0 : aligned[31:1]+aligned[0];
    reg [15:0] weights [0:3];
    reg [23:0] den [0:3];
    reg [30:0] held;
    assign weight = weights[read_head];
    wire [30:0] d = {den[read_head],7'b0} - den[read_head];
    assign denominator = d[29:0];
    assign alpha = valid && op==ALPHA ? product[30:0] : held;

    always @(posedge clk) begin
        score_valid <= !reset && valid && op==SCORE;
        if (rounded>32767) score <= 16'h7fff;
        else if (rounded < -32768) score <= 16'h8000;
        else score <= rounded[15:0];
        lut_read <= !reset && valid && (op==EXP_ATTN || op==EXP_OUT);
        lut_addr <= u[6:1];
        high <= {high[0],u[0]};
        output_mode <= {output_mode[0],op==EXP_OUT};
        init_sum <= {init_sum[0],first};
        pending <= !reset && lut_read;
        shift0 <= u[15:7];
        shift1 <= shift0;
        head0 <= head;
        head1 <= head0;
        mass_valid <= !reset && pending;
        mass <= exponential;
        if (!reset && pending && !output_mode[1]) begin
            weights[head1] <= exponential[15:0];
            den[head1] <= (init_sum[1] ? 24'b0 : den[head1]) + exponential[15:0];
        end
        if (valid && op==ALPHA) held <= product[30:0];
    end
endmodule
