`timescale 1ns/1ps
// One in-place MEM1 Q9 correction pass. All ports are sampled on rising edges.
// ROM read at E returns at E+10. SRAM read at E returns at E+1.
// SRAM x32 offsets: logits [0,1024), ring [1024,1200), codes [1200,1456),
// two-bit counts [1456,1584).
module nf_memory (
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
    localparam [4:0] IDLE=0, HEADER=1, APPEND_READ=2, APPEND_WRITE=3, CLEAR=4,
                     HIST_READ=5, HIST_SAVE=6, CODE_READ=7, CODE_SAVE=8,
                     CODE_UPDATE=9, CODE_WRITE=10, STREAM=11, ACTION=12,
                     COUNT_READ=13, COUNT_SAVE=14, COUNT_UPDATE=15, COUNT_WRITE=16;
    localparam [10:0] HISTORY=1024, CODES=1200, COUNTS=1456;

    reg [4:0] state;
    reg [3:0] phase;
    reg [1:0] hdr_index;
    reg [10:0] current;
    reg [8:0] span;
    reg keyed, primed;
    reg [7:0] last_action;
    reg [3:0] payload;
    wire boot = !primed && current!=0;
    wire [7:0] action_byte = rom_rdata[{current[1:0],3'b000} +: 8];
    wire [1:0] increment_to_store = last_action[{current[10:9],1'b0} +: 2];
    assign ready = !reset && state==IDLE;

    // Two token IDs and payloads per word. The ring persists between predictions.
    reg [8:0] head, used, scan_ptr, scan_step;
    reg [8:0] clear_at;
    reg [14:0] candidate, previous, older;
    reg [10:0] second;
    wire [14:0] history_value = scan_step>used ? 15'd0 :
                               (scan_ptr[0] ? ram_rdata[30:16] : ram_rdata[14:0]);
    wire [8:0] scan_age = scan_step - 9'd2;
    wire [3:0] band = 4'd1 + (scan_age<=span) + (scan_age<=48)
                             + (scan_age<=12) + (scan_age<=2);
    wire same = previous[10:0]==current;
    wire both = same && second!=0 && history_value[10:0]==second;
    reg [3:0] proposal, old_code;
    reg [31:0] code_word;
    wire [4:0] bit_offset = {candidate[2:0],2'b00};
    wire [3:0] copy_code = old_code>proposal ? old_code : proposal;

    // Saturating count update. The key intersection may contribute four.
    reg [1:0] old_count;
    wire [4:0] count_offset = {candidate[3:0],1'b0};
    wire [3:0] hits = candidate[14:11] & last_action[7:4];
    wire [2:0] increment = keyed ? (3'd0+hits[0]+hits[1]+hits[2]+hits[3])
                                 : {1'b0,candidate[12:11]};
    wire [2:0] next_count = {1'b0,old_count} + increment;

    // A 40-word ROM burst per group: eight correction-table words, 32 pairs.
    // Responses are tagged one request behind. Slot 40 drains the final pair.
    reg [4:0] group_id;
    reg [5:0] slot;
    wire [4:0] pair_index = slot[4:0] - 5'd8;
    reg outstanding, requested_pair, work_pair;
    reg [2:0] requested_table;
    reg [9:0] requested_index, work_index;
    reg [31:0] table_words [0:7];
    reg [31:0] coefficients;
    reg [7:0] states;
    reg [3:0] counters;
    reg [31:0] logits;
    reg [15:0] result_lo;

    // One signed lane handles each half. The 18-bit datapath includes a guard bit.
    wire high_lane = phase>=6;
    wire [3:0] selected = high_lane ? states[7:4] : states[3:0];
    wire [15:0] entry = high_lane ? coefficients[31:16] : coefficients[15:0];
    wire [1:0] count = high_lane ? counters[3:2] : counters[1:0];
    wire [15:0] logit = high_lane ? logits[31:16] : logits[15:0];
    wire [31:0] lut_word = table_words[selected[3:1]];
    wire [15:0] correction = selected[0] ? lut_word[31:16] : lut_word[15:0];
    wire signed [17:0] bias = {{7{entry[7]}},entry[7:0],3'b000};
    wire signed [17:0] reuse = selected==0 ? 18'sd0 :
                               {{6{entry[15]}},entry[15:8],4'b0000};
    wire signed [17:0] base = {{2{logit[15]}},logit};
    wire signed [17:0] offset = {{6{correction[7]}},correction[7:0],4'b0000};
    wire signed [17:0] gain = {{7{correction[15]}},correction[15:8],3'b000};
    // Unseen symbols have count zero. Seen counts 0..3 center to -1..2.
    wire signed [17:0] effect = (selected==0 || count==1) ? 18'sd0 :
                                 count==0 ? -gain : count==2 ? gain : (gain <<< 1);
    reg signed [17:0] token_sum, state_sum, delta, total;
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
                ACTION: begin
                    rom_en=phase==0;
                    rom_addr=11'd1028+(boot ? 9'd0 : current[10:2]);
                end
                APPEND_READ, APPEND_WRITE: begin
                    ram_en=1;
                    ram_write=state==APPEND_WRITE;
                    ram_addr=HISTORY+head[8:1];
                    if (head[0])
                        ram_wdata={1'b0,payload,current,ram_rdata[15:0]};
                    else
                        ram_wdata={(used==352 ? ram_rdata[31:16] : 16'd0),1'b0,payload,current};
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
                COUNT_READ, COUNT_WRITE: begin
                    ram_en=1; ram_write=state==COUNT_WRITE;
                    ram_addr=COUNTS+candidate[10:4];
                    ram_wdata=code_word;
                end
                STREAM: begin
                    if (phase==0) begin
                        rom_en=slot<40;
                        if (slot<8) rom_addr=11'd1540+{group_id,slot[2:0]};
                        else rom_addr=11'd4+{group_id,pair_index};
                        if (outstanding && requested_pair) begin
                            ram_en=1; ram_addr=CODES+requested_index[9:2];
                        end
                    end else if (work_pair && phase==1) begin
                        ram_en=1;
                        ram_addr=COUNTS+work_index[9:3];
                    end else if (work_pair && (phase==2 || phase==9)) begin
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
            primed<=0;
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
                    if ((hdr_index==0 && rom_rdata!=32'h314d454d) ||
                        (hdr_index==1 && rom_rdata[31:1]!=31'h04000000) ||
                        (hdr_index==2 && (rom_rdata!={7'd0,span,16'd352} ||
                                          span==0 || span>=350)) ||
                        (hdr_index==3 && rom_rdata!={16'd9,16'd32})) begin
                        done<=1;
                        error<=1;
                        state<=IDLE;
                    end else if (hdr_index==1) keyed<=rom_rdata[0];
                    else if (hdr_index==3) state<=ACTION;
                end
            end
            // Starting on a nonzero input after reset needs one extra ROM
            // read for the predecessor action of token zero.
            ACTION: begin
                if (phase!=10) phase<=phase+1'b1;
                else begin
                    phase<=0;
                    primed<=1;
                    if (boot) last_action<=rom_rdata[7:0];
                    else begin
                        payload<=keyed ? last_action[3:0] : {2'b0,increment_to_store};
                        last_action<=action_byte;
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
                head<=head==351 ? 9'd0 : head+1'b1;
                if (used<352) used<=used+1'b1;
                state<=CLEAR;
            end
            CLEAR: begin
                clear_at<=clear_at+1'b1;
                if (clear_at==383) begin
                    group_id<=0;
                    slot<=0;
                    phase<=0;
                    outstanding<=0;
                    work_pair<=0;
                    scan_step<=1;
                    state<=used==0 ? STREAM : HIST_READ;
                end
            end
            // Gather two predecessors before updating a candidate. At the
            // left story boundary the scan shifts in zero, never stale SRAM.
            HIST_READ: state<=HIST_SAVE;
            HIST_SAVE: begin
                scan_ptr<=scan_ptr==0 ? 9'd351 : scan_ptr-1'b1;
                if (scan_step<=2) begin
                    if (scan_step==1) candidate<=history_value;
                    else begin previous<=history_value; second<=history_value[10:0]; end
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
            CODE_WRITE: state<=COUNT_READ;
            COUNT_READ: state<=COUNT_SAVE;
            COUNT_SAVE: begin
                code_word<=ram_rdata;
                old_count<=ram_rdata[count_offset +: 2];
                state<=COUNT_UPDATE;
            end
            COUNT_UPDATE: begin
                code_word[count_offset +: 2]<=next_count[2] ? 2'd3 : next_count[1:0];
                state<=COUNT_WRITE;
            end
            COUNT_WRITE: begin
                candidate<=previous;
                previous<=older;
                scan_step<=scan_step+1'b1;
                state<=(scan_age==used || scan_step==352) ? STREAM : HIST_READ;
            end
            STREAM: begin
                phase<=phase==9 ? 4'd0 : phase+1'b1;
                if (phase==0) begin
                    if (outstanding) begin
                        if (requested_pair) coefficients<=rom_rdata;
                        else table_words[requested_table]<=rom_rdata;
                    end
                    work_pair<=outstanding && requested_pair;
                    work_index<=requested_index;
                    outstanding<=slot<40;
                    requested_pair<=slot>=8;
                    requested_table<=slot[2:0];
                    requested_index<={group_id,pair_index};
                    if (slot==39 && group_id!=31) begin
                        group_id<=group_id+1'b1;
                        slot<=0;
                    end else slot<=slot+1'b1;
                end else if (work_pair) case (phase)
                    1: states<=ram_rdata[{work_index[1:0],3'b000} +: 8];
                    2: counters<=ram_rdata[{work_index[2:0],2'b00} +: 4];
                    3,6: begin
                        if (phase==3) logits<=ram_rdata;
                        else result_lo<=saturated;
                        token_sum<=bias+reuse;
                        state_sum<=offset+effect;
                    end
                    4,7: delta<=token_sum+state_sum;
                    5,8: total<=base+delta;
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
