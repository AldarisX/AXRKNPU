// program.hpp - ordered device work and submission
#pragma once

#include "error.hpp"
#include "device.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace rknpu {

namespace detail {
struct ProgramState;
struct ProgramAccess;
}  // namespace detail

// Public parameter blocks for the high-level feature operators.
// When Conv2dAttrs::silu_scaled is set, the caller pre-scales the convolution
// weights and bias by this factor. The custom SiLU LUT maps F*u back to
// SiLU(x); the encoder normally restores the output with a broadcast Mul, or
// with silu_scaled_keep leaves it scaled by 1/kSiluScaledRestore for the
// consumer to fold into its input weights.
inline constexpr float kSiluScaledWeightScale = 1.0f / 22.13043f;
// Exact FP16 power-of-two restore factor (0x1c00). The normal silu_scaled path
// multiplies its output by this value; with silu_scaled_keep the output stays
// scaled by 1/kSiluScaledRestore and the consumer multiplies its input weights
// by kSiluScaledRestore.
inline constexpr float kSiluScaledRestore = 0.00390625f;
// RK3588 direct offset SiLU writes FP16 SiLU(x) + this constant directly
// (no FP32 intermediate or conversion task). The constant is above the SiLU
// minimum (-0.2785) so every value stays positive (the hardware's signed
// near-zero decode fault is avoided), and it is chosen in the [0.25,0.5) FP16
// bin to keep the quantization step small. The consumer must compensate the
// offset, e.g. by subtracting offset * sum(input weights) from its bias.
inline constexpr float kSiluDirectOutputOffset = 0.3125f;

struct Conv2dAttrs {
    uint32_t kernel = 0;
    uint32_t stride = 1;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
    bool depthwise = false;
    bool silu = false;  // fused SiLU after bias
    // Weights and bias must already be multiplied by kSiluScaledWeightScale.
    // Requires silu=true, N%16==0, N/H/W <= 8192, and no residual Add.
    bool silu_scaled = false;
    // Keep the scaled FP16 SiLU intermediate in the output instead of
    // appending the broadcast Mul restore task. Requires silu_scaled=true;
    // the output is SiLU(x)/kSiluScaledRestore, so the consumer must multiply
    // its input weights by kSiluScaledRestore.
    bool silu_scaled_keep = false;
    // RK3588 only, host-weight conv2d and compact C=3 APIs: write FP16
    // SiLU(x)+kSiluDirectOutputOffset directly instead of a separate FP32
    // intermediate and conversion task. Requires silu=true, no residual, and
    // a single input-channel chunk. The caller must compensate the offset in
    // the consumer's bias. The host-weight API applies the internal hardware
    // bias shift itself; callers of conv2d_compact_c3 must add
    // Device::conv_silu_bias_shift() to their bias buffer values.
    bool silu_direct_offset = false;
    // Use the wider-range direct LUT (output range ~±256, 4x coarser steps)
    // for early layers whose activations can exceed the default ~64 ceiling.
    // Requires silu_direct_offset=true.
    bool silu_direct_wide = false;
    // Use the mid-range Q9 direct LUT (output range ~±128, 2x coarser steps)
    // for compact C=3 stems whose activations exceed ~64 but stay below 128.
    // Requires silu_direct_offset=true; mutually exclusive with
    // silu_direct_wide.
    bool silu_direct_mid = false;
    // Use the Q6 direct LUT (output range ~±1024, 16x coarser steps) for a
    // compact C=3 stem whose worst-case activation bound exceeds the wide
    // range. Requires silu_direct_offset=true; mutually exclusive with the
    // mid and wide tables.
    bool silu_direct_q6 = false;
    // The input feature carries a constant offset (for example
    // kSiluDirectOutputOffset from a silu_direct_offset producer). The
    // convolution pads with this value so a constant bias correction is exact
    // at the spatial borders. Must be exactly representable in FP16.
    // Supported on RK3588.
    float input_offset = 0.0f;
};

// Raw INT8 dense convolution geometry. Input, weights and output are raw
// Buffers in the active architecture's INT8 layouts (see Device's int8
// storage/pack helpers). The current RK3588 implementation supports
// kernel=3, stride 1 or 2, pad=1 and writes raw INT32 accumulators only.
struct Int8Conv2dAttrs {
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t cin = 0;
    uint32_t cout = 0;
    uint32_t kernel = 0;
    uint32_t stride = 1;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
};

struct MaxPool2dAttrs {
    uint32_t kernel_h = 0;
    uint32_t kernel_w = 0;
    uint32_t stride_h = 1;
    uint32_t stride_w = 1;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
};

enum class BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
};

// A Program owns an ordered list of device operations. It does not build a
// graph, reorder operations, or fall back to the CPU. Feature operators take
// FP16 feature tensors created by Device::create_feature_tensor; host I/O uses
// Device::write_feature/read_feature. Weight and bias buffers are supplied
// already packed in the backend's native layouts.
class Program {
public:
    explicit Program(Device device);
    ~Program();

    Program(Program&&) noexcept;
    Program& operator=(Program&&) noexcept;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    bool empty() const noexcept;
    void clear();
    void submit();
    // Upper bound on the NPU cores a parallel task group may use (RK3588 has
    // three). 0 restores the hardware default; 1 disables multi-core
    // dispatch and keeps every task on the serial core-0 chain. Groups of
    // mutually independent tasks (currently the RK3588 MatMul M tiles) may
    // be spread over several cores; each group is separated from dependent
    // work by a synchronous submission barrier, so results stay ordered.
    void set_core_limit(uint32_t cores);

    // Group several mutually independent task lanes into one submission
    // schedule. Call begin_parallel_batch(), then for every lane call
    // begin_batch_lane() ... end_batch_lane(); end_parallel_batch() closes
    // the batch. The scheduling slices of all lanes are merged by index:
    // the per-core task chains of the lanes that still have a slice at that
    // index are redistributed round-robin over up to the hardware core count,
    // so independent lanes share one submission barrier instead of one per
    // lane. A lane's chains stay intact on a core (original ordering and LUT
    // reloads preserved); a slice whose lane tail is a PPU task that needs the
    // driver cleanup reset is not merged, and lanes with fewer slices simply
    // stop participating once exhausted. Lanes must be truly independent
    // (no data dependence between lanes). Batches with fewer than two
    // non-empty lanes are ignored and submit normally.
    void begin_parallel_batch();
    void begin_batch_lane();
    void end_batch_lane();
    void end_parallel_batch();

    // Feature operators. Shapes are inferred from the tensors; unsupported
    // geometry is rejected by the backend before any task is emitted.
    void conv2d(const Tensor& input, const Buffer& native_weight,
                const Tensor& output, const Conv2dAttrs& attrs);
    void conv2d(const Tensor& input, const Buffer& native_weight,
                const Buffer& bias, const Tensor& output,
                const Conv2dAttrs& attrs);
    // Depthwise native weights must use the padded layout/size returned by
    // Device::pack_depthwise_weight_fp16. For C%32==24 the padded 32-channel
    // tail tile also reads up to align32(C) bias entries, so the bias buffer
    // must cover that padding; the host-weight overloads handle both.
    // Fused dense conv + bias + optional SiLU + residual Add. The residual
    // must be an aligned FP16 Feature with the same shape as output. SiLU
    // convolutions add the residual in the final FP32->FP16 converter task and
    // require H*W to be a multiple of 4; no-SiLU convolutions add it in the
    // convolution band task. Requires C=8/C%16==0, N%8==0 and a bias; depthwise
    // and low-channel padded-output paths are not supported.
    void conv2d_add(const Tensor& input, const Buffer& native_weight,
                    const Buffer& bias, const Tensor& residual,
                    const Tensor& output, const Conv2dAttrs& attrs);
    // Host-weight convenience: dense weight is FP32 [N][C][K][K] and
    // depthwise weight is FP32 [C][1][K][K] (flattened); bias is FP32 [N] or
    // empty for no bias.  The library packs the weights for the active SoC,
    // applies SoC-specific input-channel tiling internally when required, and
    // applies fused SiLU after the final partial sum. The *_add variant also
    // adds a same-shape FP16 residual to the final output. Compact C=3 input
    // uses conv2d_compact_c3 instead.
    void conv2d(const Tensor& input, const std::vector<float>& weight_nchw,
                const std::vector<float>& bias, const Tensor& output,
                const Conv2dAttrs& attrs);
    void conv2d_add(const Tensor& input, const std::vector<float>& weight_nchw,
                    const std::vector<float>& bias, const Tensor& residual,
                    const Tensor& output, const Conv2dAttrs& attrs);
    // Raw INT8 dense convolution into an INT32 accumulator. No bias, SiLU or
    // dequantization is applied here; callers requantize the raw result.
    void conv2d_int8(const Buffer& input, const Buffer& native_weight,
                     const Buffer& output, const Int8Conv2dAttrs& attrs);
    void max_pool2d(const Tensor& input, const Tensor& output,
                    const MaxPool2dAttrs& attrs);
    void upsample2x(const Tensor& input, const Tensor& output);
    void concat(const std::vector<const Tensor*>& inputs, const Tensor& output);
    void split(const Tensor& input,
               const std::vector<const Tensor*>& outputs);
    void binary(BinaryOp op, const Tensor& a, const Tensor& b,
                const Tensor& output);
    // Per-channel broadcast: A and output are Feature [C][H][W]; the channel
    // vector is a contiguous FP16 [C] tensor. Supported: Add, Mul, Div, Max.
    // The vector must be compact [C] FP16, not an aligned [C][1][1] Feature.
    void binary_broadcast(BinaryOp op, const Tensor& a,
                          const Tensor& channel_vector, const Tensor& output);
    // Row-wise FP16 softmax over H for each channel of a [C][H][1] Feature
    // tensor. Requires W == 1, C % 16 == 0 and H <= 1022 (RK3588 additionally
    // requires H % 4 == 0). The implementation is pure NPU: chained PPU
    // MaxPool, DPU EW (including per-channel broadcast), LUT Exp and
    // depthwise-conv row-sum reductions. `scale` (> 0) computes
    // softmax(scale * input) by folding the factor into the Exp pre-scale;
    // the default is 1.
    // `fuse_exp_shift` selects the fast path: it generates a per-channel FP32
    // shift on the device and fuses it into the Exp LUT, removing the full
    // shift pass. It requires the 3-core fused shape (C >= 96, H >= 16), one
    // channel band per core, and a max plan with padding (the attention shape
    // uses such a plan); the default false keeps the generic path.
    void softmax(const Tensor& input, const Tensor& output, float scale = 1.0f,
                 bool fuse_exp_shift = false);
    // Multiply a Feature by a scalar. The scalar is converted to FP16 and
    // applied through the per-channel broadcast Mul path, so C%16==0 is
    // required (used for attention score scaling).
    void scale(const Tensor& input, float scalar, const Tensor& output);
    void sigmoid(const Tensor& input, const Tensor& output);

    // Standalone activations composed from pure-NPU primitives. Both require
    // aligned Feature tensors of the same shape and C%16==0 (EW requirement).
    // silu(x)=x*sigmoid(x): Sigmoid LUT into a temporary buffer, then Mul.
    // relu(x)=max(x,0): Sub(x,x) into a temporary zero buffer, then Max.
    void silu(const Tensor& input, const Tensor& output);
    void relu(const Tensor& input, const Tensor& output);

    // Device-side B packing: convert a contiguous FP16 [N,K] matrix (B^T in
    // normal row-major layout) to the backend native MatMul B layout. RK356x
    // uses [N/8][K/16][8][16]; RK3588 uses [align32(N)/16][align32(K)/32][16][32]
    // with zero-padded N rows and K tails. Uses DPU copies; it is a layout
    // conversion. When destination_zero_filled is true the caller guarantees
    // the destination padding is already zero (for example a freshly
    // allocated buffer) and no zero-fill tasks are emitted.
    void pack_matmul_b_transposed(const Tensor& transposed,
                                  const Buffer& native_b,
                                  bool destination_zero_filled = false);

    // Device-side layout transpose between a Feature tensor [C][H][W]
    // (C%16==0) and a contiguous normal FP16 matrix [T][C], T=H*W.
    // feature_to_normal writes normal[t,c] = feature[c,h,w], t=h*W+w;
    // normal_to_feature writes the inverse into a Feature tensor whose
    // logical element count matches (typically [C][T][1]).
    void feature_to_normal(const Tensor& feature, const Tensor& normal);
    void normal_to_feature(const Tensor& normal, const Tensor& feature);

    // Logical transpose of a Feature: input [C][H][W] (T=H*W) ->
    // output [T][C][1], output[t][c] = input[c][h][w] for t=h*W+w.
    // RK356x requires C%4==0, T%4==0 and bounded block count
    // (C/4)*(T/4)<=16384; RK3588 requires C%16==0, T%8==0 and C<=1024.
    void transpose_feature(const Tensor& input, const Tensor& output);
    // Concatenated form of transpose_feature for independent heads. Each
    // input is a Feature [C][H][W] (T=H*W); the output is a Feature
    // [count*stride][C][1] where stride = output.C/count >= T. Input h is
    // transposed into output channels [h*stride, h*stride+T); the remaining
    // T..stride-1 channels of each block are padding. With stride == T the
    // output is the plain channel concatenation of all transposed inputs.
    // Every input must have the same shape and count must be non-zero;
    // stride must be aligned to the backend's feature channel atom. The
    // call must be made outside an open parallel batch or group. When
    // stride > T the padding channels are zero on the optimized RK3588 path
    // but are left untouched by the per-input fallback, so pass a
    // zero-initialized output. Backends without a combined path encode one
    // transpose_feature per input into the corresponding channel slice.
    void transpose_feature_concat(const std::vector<Tensor>& inputs,
                                  const Tensor& output);

    // FP16 matrix products. B is the backend's native buffer from
    // pack_matmul_weight_fp16 / pack_matmul_b_transposed (RK356x:
    // [N/8][K/16][8][16]; RK3588: [align32(N)/16][align32(K)/32][16][32]).
    // Both overloads write an FP16 Feature [C=N][H=M][W=1] whose logical
    // element output[n][m] is (A*B)[m][n] (the feature layout holds the
    // transpose). There is no FP32 matrix output path.
    //   matmul_normal_a: A is a contiguous FP16 [M][K] tensor (normal layout).
    //   matmul_native_a: A is a Feature [C=K][H=M][W=1]; the backend reads
    //                    that feature's native layout (RK356x:
    //                    [K/4][align4(M)][4], RK3588: [K/8][M][8]), with
    //                    A[m][k] = A_feature[k][m]. RK3588 native A supports
    //                    K%16 (zero-padded to 32 by the packed weight) and
    //                    N%8 (the extra output channels use the feature's
    //                    32-channel tail allocation); normal A still needs
    //                    K%32 because its rows are not repacked.
    void matmul_normal_a(const Tensor& a, const Buffer& native_b,
                         const Tensor& output);
    void matmul_native_a(const Tensor& a, const Buffer& native_b,
                         const Tensor& output);

    // First-layer compact C=3 convolution. The input buffer is the compact
    // NHWC FP16 layout produced by Device::pack_compact_c3_nchw_fp16
    // (ceil(3W/4) 4-lane groups per row); the weight buffer is the
    // [N/8][K*K][8][4] FP16 layout produced by
    // Device::pack_conv_weight_c3_fp16. Output is a normal Feature tensor
    // with N channels. Optional FP32 bias and fused SiLU follow the same
    // attributes as conv2d; depthwise is not supported here. When
    // attrs.silu_direct_offset is set, the bias buffer must already include
    // Device::conv_silu_bias_shift() (see Conv2dAttrs).
    void conv2d_compact_c3(const Buffer& input, uint32_t h, uint32_t w,
                           const Buffer& weight, const Tensor& output,
                           const Conv2dAttrs& attrs);
    void conv2d_compact_c3(const Buffer& input, uint32_t h, uint32_t w,
                           const Buffer& weight, const Buffer& bias,
                           const Tensor& output, const Conv2dAttrs& attrs);


private:
    explicit Program(std::shared_ptr<detail::ProgramState> state);

    std::shared_ptr<detail::ProgramState> state_;

    friend struct detail::ProgramAccess;
};

}  // namespace rknpu
