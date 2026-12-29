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

    // Feature operators. Shapes are inferred from the tensors; unsupported
    // geometry is rejected by the backend before any task is emitted.
    void conv2d(const Tensor& input, const Buffer& native_weight,
                const Tensor& output, const Conv2dAttrs& attrs);
    void conv2d(const Tensor& input, const Buffer& native_weight,
                const Buffer& bias, const Tensor& output,
                const Conv2dAttrs& attrs);
    // Fused dense conv + bias + optional SiLU + residual Add. The residual
    // must be an aligned FP16 Feature with the same shape as output. SiLU
    // convolutions add the residual in the final FP32->FP16 converter task and
    // require H*W to be a multiple of 4; no-SiLU convolutions add it in the
    // convolution band task. Requires C=8/C%16==0, N%8==0 and a bias; depthwise
    // and low-channel padded-output paths are not supported.
    void conv2d_add(const Tensor& input, const Buffer& native_weight,
                    const Buffer& bias, const Tensor& residual,
                    const Tensor& output, const Conv2dAttrs& attrs);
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
    // tensor. Requires W == 1, C % 16 == 0 and H <= 1022. The implementation
    // is pure NPU: chained PPU MaxPool, DPU EW, LUT Exp and depthwise-conv
    // row-sum reductions. `scale` (> 0) computes softmax(scale * input) by
    // folding the factor into the Exp pre-scale; the default is 1.
    void softmax(const Tensor& input, const Tensor& output, float scale = 1.0f);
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
    // normal row-major layout) to the backend native MatMul B layout
    // [N/8][K/16][8][16]. Uses DPU strided copies; it is a layout conversion.
    void pack_matmul_b_transposed(const Tensor& transposed,
                                  const Buffer& native_b);

    // Device-side layout transpose between a Feature tensor [C][H][W]
    // (C%16==0) and a contiguous normal FP16 matrix [T][C], T=H*W.
    // feature_to_normal writes normal[t,c] = feature[c,h,w], t=h*W+w;
    // normal_to_feature writes the inverse into a Feature tensor whose
    // logical element count matches (typically [C][T][1]).
    void feature_to_normal(const Tensor& feature, const Tensor& normal);
    void normal_to_feature(const Tensor& normal, const Tensor& feature);

    // Logical transpose of a Feature: input [C][H][W] (T=H*W) ->
    // output [T][C][1], output[t][c] = input[c][h][w] for t=h*W+w.
    // Requires C%4==0, T%4==0 and bounded block count (C/4)*(T/4)<=16384.
    void transpose_feature(const Tensor& input, const Tensor& output);

    // FP16 matrix products. B is the native [N/8][K/16][8][16] buffer from
    // pack_matmul_weight_fp16 / pack_matmul_b_transposed. Both overloads write
    // an FP16 Feature [C=N][H=M][W=1] whose logical element output[n][m] is
    // (A*B)[m][n] (the feature layout holds the transpose). There is no FP32
    // matrix output path.
    //   matmul_normal_a: A is a contiguous FP16 [M][K] tensor (normal layout).
    //   matmul_native_a: A is a Feature [C=K][H=M][W=1]; hardware reads the
    //                    A-native [K/4][align4(M)][4] layout, i.e. A[m][k] =
    //                    A_feature[k][m].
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
    // attributes as conv2d; depthwise is not supported here.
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
