`timescale 1ns/1ps
module check_tb;
    reg clk;
    reg [30:0] flags;
    wire post, post_first, use_weight, use_alpha;
    wire [1:0] post_op, post_head, read_head;
    wire reset, mult, valid, first, read_sum, norm_start, use_sum, use_dot;
    wire [1:0] op, pair_index;
    wire [2:0] slot;
    wire [5:0] channel;
    assign {reset,mult,valid,op,slot,pair_index,first,read_sum,channel,
            norm_start,use_sum,use_dot,post,post_op,post_head,read_head,
            post_first,use_weight,use_alpha} = flags;
    reg [31:0] query_pair;
    reg [63:0] codes;
    reg [30:0] alpha_in;
    reg [31:0] lut [0:63];
    reg [31:0] lut_word;
    reg [16:0] score_ref;
    reg [31:0] mass_ref;
    reg [6:0] lut_ref;
    wire score_valid, mass_valid, lut_read;
    wire [5:0] lut_addr;
    wire [15:0] weight;
    wire signed [15:0] score;
    wire [29:0] denominator;
    wire [30:0] mass, staged;
    wire [30:0] alpha = use_alpha ? staged : alpha_in;
    always @(posedge clk) if (lut_read) lut_word <= lut[lut_addr];
    reg signed [31:0] a_in;
    reg signed [17:0] b;
    reg signed [47:0] raw;
    reg [29:0] divisor_in;
    wire [29:0] divisor = use_sum ? denominator : divisor_in;
    reg [24:0] reciprocal;
    wire dot_valid, sum_valid, result_valid, norm_busy, norm_valid, bare_valid;
    wire [1:0] dot_head;
    wire signed [27:0] dot;
    wire signed [47:0] sum;
    wire signed [49:0] result, bare;
    wire signed [15:0] normalized;
    wire signed [31:0] a = use_dot ? dot : (use_weight ? $signed({16'b0,weight}) : a_in);
    wire signed [47:0] value = use_sum ? sum : raw;
    reg [50:0] prod_ref;
    reg [30:0] dot_ref;
    reg [48:0] sum_ref;
    reg [17:0] norm_ref;

    nf_attention tile(.*);
    nf_attention_post epilogue(.valid(post), .op(post_op), .head(post_head),
        .first(post_first), .product(result), .alpha(staged), .*);
    nf_helper helper(.valid(mult), .*);
    nf_mul32x18 standalone(.valid(mult), .result_valid(bare_valid), .result(bare), .*);

    integer fd, fields, cycles, products, dots, reads, normalized_values, scores, masses;
    initial begin
        $readmemh("table.hex",lut);
        scores=0;
        masses=0;
        clk=0;
        cycles=0;
        products=0;
        dots=0;
        reads=0;
        normalized_values=0;
        fd = $fopen("vectors.txt","r");
        if (!fd) $fatal(1,"missing vectors");
        while (!$feof(fd)) begin
            fields = $fscanf(fd,"%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                flags,query_pair,codes,alpha_in,a_in,b,raw,divisor_in,reciprocal,
                prod_ref,dot_ref,sum_ref,norm_ref,score_ref,mass_ref,lut_ref);
            if (fields != 16) $fatal(1,"malformed vector");
            #12;
            if (!reset && (mult || norm_start) && norm_busy) $fatal(1,"helper collision");
            if (use_sum && (!sum_valid || sum !== raw)) $fatal(1,"sum dependency");
            if (use_dot && (!dot_valid || a !== a_in)) $fatal(1,"dot dependency");
            if (post && !result_valid) $fatal(1,"post dependency");
            if (use_weight && a !== a_in) $fatal(1,"weight dependency");
            if (use_alpha && alpha !== alpha_in) $fatal(1,"alpha dependency");
            if (use_sum && divisor !== divisor_in) $fatal(1,"denominator dependency");
            clk=1;
            #1;
            if (result_valid !== prod_ref[50] || bare_valid !== prod_ref[50] ||
                    (result_valid && (result !== prod_ref[49:0] || bare !== result)))
                $fatal(1,"cycle %0d product expected %h got %h bare %h",cycles,
                       prod_ref,{result_valid,result},{bare_valid,bare});
            if (dot_valid !== dot_ref[30] || (dot_valid && {dot_head,dot} !== dot_ref[29:0]))
                $fatal(1,"cycle %0d QK expected %h got %h",cycles,dot_ref,{dot_valid,dot_head,dot});
            if (sum_valid !== sum_ref[48] || (sum_valid && sum !== sum_ref[47:0]))
                $fatal(1,"cycle %0d PV expected %h got %h",cycles,sum_ref,{sum_valid,sum});
            if ({norm_busy,norm_valid} !== norm_ref[17:16] ||
                    (norm_valid && normalized !== norm_ref[15:0]))
                $fatal(1,"cycle %0d norm expected %h got %h",cycles,norm_ref,
                       {norm_busy,norm_valid,normalized});
            if (score_valid !== score_ref[16] || (score_valid && score !== score_ref[15:0]))
                $fatal(1,"cycle %0d score expected %h got %h",cycles,score_ref,score);
            if (lut_read !== lut_ref[6] || (lut_read && lut_addr !== lut_ref[5:0]))
                $fatal(1,"cycle %0d LUT expected %h got %h",cycles,lut_ref,lut_addr);
            if (mass_valid !== mass_ref[31] || (mass_valid && mass !== mass_ref[30:0]))
                $fatal(1,"cycle %0d mass expected %h got %h",cycles,mass_ref,mass);
            scores = scores + score_valid;
            masses = masses + mass_valid;
            products = products + result_valid;
            dots = dots + dot_valid;
            reads = reads + sum_valid;
            normalized_values = normalized_values + norm_valid;
            cycles = cycles+1;
            #12 clk=0;
        end
        if (products<100 || dots<4 || reads<64 || normalized_values<128)
            $fatal(1,"insufficient vectors");
        $display("PASS %0d cycles, %0d products, %0d QK dots, %0d PV reads, %0d normalized, %0d scores, %0d masses",
                 cycles,products,dots,reads,normalized_values,scores,masses);
        $finish;
    end
endmodule
