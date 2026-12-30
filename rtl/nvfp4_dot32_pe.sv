// Synthesizable 32-lane E2M1 (MXFP4/NVFP4) dot-product PE with exact 14-bit
// signed accumulator (prevents 13-bit overflow at max |acc_x4| = 4608).
module nvfp4_dot32_pe #(
    parameter int LANES = 32
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    output logic               in_ready,
    input  logic [LANES*4-1:0] act_e2m1,
    input  logic [LANES*4-1:0] wgt_e2m1,
    output logic               out_valid,
    input  logic               out_ready,
    output logic signed [13:0] acc_x4
);
    function automatic logic signed [4:0] decode_e2m1_x2(input logic [3:0] code);
        logic signed [4:0] mag;
        begin
            case (code[2:0])
                3'd0: mag = 5'sd0;
                3'd1: mag = 5'sd1;
                3'd2: mag = 5'sd2;
                3'd3: mag = 5'sd3;
                3'd4: mag = 5'sd4;
                3'd5: mag = 5'sd6;
                3'd6: mag = 5'sd8;
                default: mag = 5'sd12;
            endcase
            decode_e2m1_x2 = code[3] ? -mag : mag;
        end
    endfunction

    logic signed [13:0] comb_sum;
    always_comb begin
        comb_sum = 14'sd0;
        for (int i = 0; i < LANES; i++) begin
            logic signed [4:0] a;
            logic signed [4:0] b;
            logic signed [9:0] prod;
            a = decode_e2m1_x2(act_e2m1[i*4 +: 4]);
            b = decode_e2m1_x2(wgt_e2m1[i*4 +: 4]);
            prod = a * b;
            comb_sum = comb_sum + 14'(prod);
        end
    end

    assign in_ready = !out_valid || out_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            acc_x4    <= 14'sd0;
        end else if (in_ready) begin
            out_valid <= in_valid;
            if (in_valid) begin
                acc_x4 <= comb_sum;
            end
        end
    end
endmodule
