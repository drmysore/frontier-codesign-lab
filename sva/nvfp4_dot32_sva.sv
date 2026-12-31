// Bindable SystemVerilog Assertions for nvfp4_dot32_pe.
module nvfp4_dot32_sva (
    input logic               clk,
    input logic               rst_n,
    input logic               in_valid,
    input logic               in_ready,
    input logic               out_valid,
    input logic               out_ready,
    input logic signed [13:0] acc_x4
);
    // Accepting a valid input produces out_valid on the next cycle.
    a_handshake_valid: assert property (
        @(posedge clk) disable iff (!rst_n)
        (in_valid && in_ready) |=> out_valid
    );

    // Output must remain stable under backpressure.
    a_bp_stable: assert property (
        @(posedge clk) disable iff (!rst_n)
        (out_valid && !out_ready) |=> (out_valid && $stable(acc_x4))
    );

    // 32 lanes * (+/-12 * +/-12) is bounded within [-4608, +4608].
    a_acc_bound: assert property (
        @(posedge clk) disable iff (!rst_n)
        out_valid |-> (acc_x4 >= -14'sd4608 && acc_x4 <= 14'sd4608)
    );

    // Reset clears out_valid and acc_x4.
    a_reset_clear: assert property (
        @(posedge clk) (!rst_n) |=> (!out_valid && acc_x4 == 14'sd0)
    );
endmodule
