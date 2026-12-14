`timescale 1ns/1ps
// One in-place GAT1 Q9 correction pass. All ports are sampled on rising edges.
// ROM read at E returns at E+10. SRAM read at E returns at E+1.
// SRAM x32 offsets: logits [0,1024), history [1024,1216), codes [1216,1472).
module nf_gate (
    input  wire        clk,
    input  wire        reset,
    input  wire        start,
    input  wire [10:0] token,
    input  wire [8:0]  expected_context,
    output wire        ready,
    output reg         done,
    output reg         error,
    output reg         rom_en,
    output reg  [10:0] rom_addr,
    input  wire [31:0] rom_rdata,
    output reg         ram_en,
    output reg         ram_write,
    output reg  [10:0] ram_addr,
    output reg  [31:0] ram_wdata,
    input  wire [31:0] ram_rdata
);
    localparam [3:0] IDLE=0, HEADER=1, APPEND_READ=2, APPEND_WRITE=3, CLEAR=4,
                     HIST_READ=5, HIST_SAVE=6, CODE_READ=7, CODE_SAVE=8,
                     CODE_UPDATE=9, CODE_WRITE=10, STREAM=11,
                     PEAK=12, MERGE=13, SELECT_BANK=14;
    localparam [10:0] HISTORY=1024, CODES=1216;

    reg [3:0] state, phase;
    reg [1:0] hdr_index;
    reg [10:0] current;
    reg [8:0] span;
    reg clearance;
    assign ready = !reset && state==IDLE;

    // Two token IDs per word. The ring persists between predictions.
    reg [8:0] head, used, scan_ptr, scan_step;
    reg [7:0] clear_at;
    reg [10:0] candidate, previous, second, older;
    wire [10:0] history_value = scan_step>used ? 11'd0 :
                               (scan_ptr[0] ? ram_rdata[26:16] : ram_rdata[10:0]);
    wire [8:0] scan_age = scan_step - 9'd2;
    wire [3:0] band = 4'd1 + (scan_age<=span) + (scan_age<=48)
                             + (scan_age<=12) + (scan_age<=2);
    wire same = previous==current;
    wire both = same && second!=0 && history_value==second;
    reg [3:0] proposal, old_code;
    reg [31:0] code_word;
    wire [4:0] bit_offset = {candidate[2:0],2'b00};
    wire [3:0] copy_code = old_code>proposal ? old_code : proposal;

    // Track the top two values independently on the even and odd IDs.
    // The final merge includes equal values, so a tie has zero clearance.
    reg [10:0] peak_index;
    reg signed [15:0] best_even, best_odd, next_even, next_odd, peak, runner;
    wire signed [15:0] even_score = ram_rdata[15:0];
    wire signed [15:0] odd_score = ram_rdata[31:16];
    wire [16:0] lead = {peak[15],peak} - {runner[15],runner};
    wire [16:0] gap_even = {peak[15],peak} - {even_score[15],even_score};
    wire [16:0] gap_odd = {peak[15],peak} - {odd_score[15],odd_score};
    reg [15:0] deficit_lo, deficit_hi;
    reg [2:0] bin_lo, bin_hi;

    function automatic [2:0] bucket(input [15:0] d);
        begin
            if (d==0) bucket=0;
            else if (d<=256) bucket=1;
            else if (d<=512) bucket=2;
            else if (d<=1024) bucket=3;
            else if (d<=1792) bucket=4;
            else if (d<=2816) bucket=5;
            else if (d<=4096) bucket=6;
            else bucket=7;
        end
    endfunction

    // Insert a 32-word gate row before the first group of every band.
    // All groups need eight offset words and 32 coefficient pairs. Retain
    // the previous request type until its response arrives ten clocks later.
    reg [4:0] group_id;
    reg [5:0] slot;
    wire [4:0] pair_index = slot[4:0] - 5'd8;
    reg [3:0] gate_id;
    reg loading_gate, requested_gate;
    wire change_band = group_id==0 || group_id==3 || group_id==7 ||
                       group_id==15 || group_id==23 ||
                       (!clearance && (group_id==1 || group_id==11));
    reg outstanding, requested_pair, work_pair;
    reg [4:0] requested_table;
    reg [9:0] requested_index, work_index;
    reg [31:0] table_words [0:7];
    reg [31:0] gate_words [0:31];
    reg [31:0] coefficients;
    reg [7:0] states;
    reg [31:0] logits;
    reg [15:0] result_lo;

    // One signed lane handles each half of the pair. The full sum needs 18 bits.
    wire high_lane = phase>=6;
    wire [3:0] selected = high_lane ? states[7:4] : states[3:0];
    wire [15:0] entry = high_lane ? coefficients[31:16] : coefficients[15:0];
    wire [15:0] logit = high_lane ? logits[31:16] : logits[15:0];
    wire [2:0] bin_id = high_lane ? bin_hi : bin_lo;
    wire [31:0] gate_word = gate_words[{selected,bin_id[2]}];
    wire [7:0] gate_byte = gate_word[{bin_id[1:0],3'b000} +: 8];
    wire [31:0] lut_word = table_words[selected[3:1]];
    wire [15:0] correction = selected[0] ? lut_word[31:16] : lut_word[15:0];
    wire signed [17:0] bias = {{7{entry[7]}},entry[7:0],3'b000};
    wire signed [17:0] reuse = selected==0 ? 18'sd0 :
                               {{6{entry[15]}},entry[15:8],4'b0000};
    wire signed [17:0] base = {{2{logit[15]}},logit};
    wire signed [17:0] adjustment = {{2{correction[15]}},correction};
    reg signed [17:0] token_sum, state_sum, ungated, gate_term, total;
    wire [15:0] saturated = (total[17:15]==3'b000 || total[17:15]==3'b111)
                          ? total[15:0] : (total[17] ? 16'h8000 : 16'h7fff);

    // Externally visible controls default to idle. A reset suppresses all writes.
    always @* begin
        rom_en=0; rom_addr=0;
        ram_en=0; ram_write=0; ram_addr=0; ram_wdata=0;
        if (!reset) begin
            case (state)
                HEADER: begin
                    rom_en=phase==0;
                    rom_addr={9'd0,hdr_index};
                end
                APPEND_READ, APPEND_WRITE: begin
                    ram_en=1;
                    ram_write=state==APPEND_WRITE;
                    ram_addr=HISTORY+head[8:1];
                    if (head[0])
                        ram_wdata={5'd0,current,ram_rdata[15:0]};
                    else
                        ram_wdata={(used==384 ? ram_rdata[31:16] : 16'd0),5'd0,current};
                end
                CLEAR: begin
                    ram_en=1; ram_write=1; ram_addr=CODES+clear_at;
                end
                HIST_READ: begin
                    ram_en=scan_step<=used;
                    ram_addr=HISTORY+scan_ptr[8:1];
                end
                CODE_READ, CODE_WRITE: begin
                    ram_en=1; ram_write=state==CODE_WRITE;
                    ram_addr=CODES+candidate[10:3];
                    ram_wdata=code_word;
                end
                PEAK: begin
                    ram_en=peak_index<1024;
                    ram_addr=peak_index;
                end
                STREAM: begin
                    if (phase==0) begin
                        rom_en=slot<40;
                        if (loading_gate) rom_addr=11'd1284+{gate_id,slot[4:0]};
                        else if (slot<8) rom_addr=11'd1028+{group_id,slot[2:0]};
                        else rom_addr=11'd4+{group_id,pair_index};
                        if (outstanding && requested_pair) begin
                            ram_en=1; ram_addr=CODES+requested_index[9:2];
                        end
                    end else if (work_pair && (phase==1 || phase==9)) begin
                        ram_en=1; ram_write=phase==9;
                        ram_addr={1'b0,work_index};
                        ram_wdata={saturated,result_lo};
                    end
                end
                default: ;
            endcase
        end
    end

    always @(posedge clk) begin
        done<=0;
        error<=0;
        if (reset) begin
            state<=IDLE;
            used<=0;
            head<=0;
        end else case (state)
            IDLE: if (start) begin
                current<=token;
                span<=expected_context;
                hdr_index<=0;
                phase<=0;
                state<=HEADER;
            end
            HEADER: begin
                if (phase!=10) phase<=phase+1'b1;
                else begin
                    phase<=0;
                    hdr_index<=hdr_index+1'b1;
                    if ((hdr_index==0 && rom_rdata!=32'h31544147) ||
                        (hdr_index==1 && rom_rdata[31:1]!=31'h04000000) ||
                        (hdr_index==2 && (rom_rdata!={7'd0,span,16'd384} ||
                                          span==0 || span>=382)) ||
                        (hdr_index==3 && rom_rdata!={16'd9,16'd32})) begin
                        done<=1;
                        error<=1;
                        state<=IDLE;
                    end else if (hdr_index==1) clearance<=rom_rdata[0];
                    else if (hdr_index==3) begin
                        clear_at<=0;
                        if (current==0) begin
                            head<=0;
                            used<=0;
                            state<=CLEAR;
                        end else state<=APPEND_READ;
                    end
                end
            end
            APPEND_READ: state<=APPEND_WRITE;
            APPEND_WRITE: begin
                scan_ptr<=head;
                head<=head==383 ? 9'd0 : head+1'b1;
                if (used<384) used<=used+1'b1;
                state<=CLEAR;
            end
            CLEAR: begin
                clear_at<=clear_at+1'b1;
                if (clear_at==255) begin
                    group_id<=0;
                    slot<=0;
                    phase<=0;
                    outstanding<=0;
                    work_pair<=0;
                    scan_step<=1;
                    peak_index<=0;
                    best_even<=16'sh8000; next_even<=16'sh8000;
                    best_odd<=16'sh8000; next_odd<=16'sh8000;
                    state<=used==0 ? PEAK : HIST_READ;
                end
            end
            // Gather two predecessors before updating a candidate. At the
            // left story boundary the scan shifts in zero, never stale SRAM.
            HIST_READ: state<=HIST_SAVE;
            HIST_SAVE: begin
                scan_ptr<=scan_ptr==0 ? 9'd383 : scan_ptr-1'b1;
                if (scan_step<=2) begin
                    if (scan_step==1) candidate<=history_value;
                    else begin previous<=history_value; second<=history_value; end
                    scan_step<=scan_step+1'b1;
                    state<=HIST_READ;
                end else begin
                    older<=history_value;
                    proposal<=band+(both ? 4'd10 : (same ? 4'd5 : 4'd0));
                    state<=CODE_READ;
                end
            end
            CODE_READ: state<=CODE_SAVE;
            CODE_SAVE: begin
                code_word<=ram_rdata;
                old_code<=ram_rdata[bit_offset +: 4];
                state<=CODE_UPDATE;
            end
            CODE_UPDATE: begin
                code_word[bit_offset +: 4]<=copy_code;
                state<=CODE_WRITE;
            end
            CODE_WRITE: begin
                candidate<=previous;
                previous<=older;
                scan_step<=scan_step+1'b1;
                state<=(scan_age==used || scan_step==384) ? PEAK : HIST_READ;
            end
            PEAK: begin
                if (peak_index!=0) begin
                    if (even_score>=best_even) begin
                        next_even<=best_even;
                        best_even<=even_score;
                    end else if (even_score>next_even) next_even<=even_score;
                    if (odd_score>=best_odd) begin
                        next_odd<=best_odd;
                        best_odd<=odd_score;
                    end else if (odd_score>next_odd) next_odd<=odd_score;
                end
                peak_index<=peak_index+1'b1;
                if (peak_index==1024) state<=MERGE;
            end
            MERGE: begin
                if (best_even>=best_odd) begin
                    peak<=best_even;
                    runner<=next_even>best_odd ? next_even : best_odd;
                end else begin
                    peak<=best_odd;
                    runner<=next_odd>best_even ? next_odd : best_even;
                end
                state<=SELECT_BANK;
            end
            SELECT_BANK: begin
                gate_id<=clearance && lead>=512 ? 4'd6 : 4'd0;
                loading_gate<=1;
                state<=STREAM;
            end
            STREAM: begin
                phase<=phase==9 ? 4'd0 : phase+1'b1;
                if (phase==0) begin
                    if (outstanding) begin
                        if (requested_gate) gate_words[requested_table]<=rom_rdata;
                        else if (requested_pair) coefficients<=rom_rdata;
                        else table_words[requested_table[2:0]]<=rom_rdata;
                    end
                    work_pair<=outstanding && requested_pair;
                    work_index<=requested_index;
                    outstanding<=slot<40;
                    requested_gate<=loading_gate;
                    requested_pair<=!loading_gate && slot>=8;
                    requested_table<=slot[4:0];
                    requested_index<={group_id,pair_index};
                    if (loading_gate && slot==31) begin
                        loading_gate<=0;
                        slot<=0;
                    end else if (slot==39 && group_id!=31) begin
                        if (change_band) begin
                            loading_gate<=1;
                            gate_id<=gate_id+1'b1;
                        end
                        group_id<=group_id+1'b1;
                        slot<=0;
                    end else slot<=slot+1'b1;
                end else if (work_pair) case (phase)
                    1: states<=ram_rdata[{work_index[1:0],3'b000} +: 8];
                    2: begin
                        logits<=ram_rdata;
                        deficit_lo<=gap_even[15:0];
                        deficit_hi<=gap_odd[15:0];
                    end
                    3,6: begin
                        if (phase==3) begin
                            bin_lo<=bucket(deficit_lo);
                            bin_hi<=bucket(deficit_hi);
                        end else result_lo<=saturated;
                        token_sum<=bias+reuse;
                        state_sum<=base+adjustment;
                    end
                    4,7: begin
                        ungated<=token_sum+state_sum;
                        gate_term<={{6{gate_byte[7]}},gate_byte,4'b0};
                    end
                    5,8: total<=ungated+gate_term;
                    9: if (work_index==1023) begin
                        done<=1;
                        state<=IDLE;
                    end
                    default: ;
                endcase
            end
            default: state<=IDLE;
        endcase
    end
endmodule
