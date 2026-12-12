// Arithmetic floor identity for symmetric rounding, independent of the
// absolute-value implementation. Prove both lanes, including the carry bit.
module shift_proof (
    input wire clk,
    input wire [31:0] state_in,
    input wire [17:0] writes,
    input wire [2:0] shift,
    output wire exact
);
    wire [31:0] state_out, history;
    wire out_valid;
    nf_shift_pair dut(.valid(1'b1), .*);
    function automatic signed [17:0] reference(
        input signed [15:0] state,
        input signed [8:0] sample,
        input [2:0] k
    );
        reg signed [17:0] ext, bias;
        begin
            ext = state;
            bias = k == 0 ? 18'sd0 : ((18'sd1 <<< (k-1)) - (state < 0));
            reference = ext - ((ext + bias) >>> k) + sample;
        end
    endfunction
    reg signed [17:0] lo, hi;
    reg [31:0] prev;
    always @(posedge clk) begin
        lo <= reference(state_in[15:0], writes[8:0], shift);
        hi <= reference(state_in[31:16], writes[17:9], shift);
        prev <= state_in;
    end
    assign exact = out_valid && prev == history &&
                   lo == {{2{state_out[15]}}, state_out[15:0]} &&
                   hi == {{2{state_out[31]}}, state_out[31:16]};
endmodule
