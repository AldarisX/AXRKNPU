// encoders.hpp - private RK3588 register encoder entry points
#pragma once

#include "arch/machine.hpp"

namespace rknpu::arch::rk3588 {

void encode_matmul(Program& program, const MatMulJob& job);
void encode_elementwise(Program& program, const ElementwiseJob& job);
void encode_concat(Program& program, const ConcatJob& job);
void encode_split(Program& program, const SplitJob& job);
void encode_activation(Program& program, const ActivationJob& job);
// Append only the activation task; the caller supplies any preceding LUT
// loader (used when several channel bands share one parallel group and all
// loaders must precede the activation tasks).
void append_activation_task(Program& program, const ActivationJob& job);
// Fused parallel SiLU (Sigmoid + Mul) over an FP16 feature. Returns false
// when the shape or program state does not allow the fused path.
bool encode_silu(Program& program, const Buffer& input, const Buffer& temp,
                 const Buffer& output, std::uint32_t c, std::uint32_t h,
                 std::uint32_t w);
void encode_pool2d(Program& program, const Pool2dJob& job);
void encode_upsample(Program& program, const UpsampleJob& job);
void encode_conv2d(Program& program, const Conv2dJob& job);
void encode_conv2d_int8(Program& program, const Int8Conv2dJob& job);
void encode_softmax(Program& program, const SoftmaxJob& job);
void encode_matmul_b_pack(Program& program, const MatMulBPackJob& job);
void encode_layout_transform(Program& program, const LayoutTransformJob& job);
void encode_feature_transpose(Program& program, const FeatureTransposeJob& job);
Conv2dChannelPlan conv2d_channel_plan(const Conv2dJob& job);

// Shared DPU helpers.
void append_lut_loader(Program& program, std::uint64_t scratch_address,
                       const std::uint32_t tables[2][513],
                       bool le_only = false);
// Linear LUT table used by the per-channel bias generator: q(u) = 16384 +
// u/2 - margin over u in [-16384,16384], fed with -max. The margin keeps the
// fused Exp2 LUT input strictly negative after truncation.
const std::uint32_t (*linear_bias_lut())[513];
// Convert an FP16 [C][1][1] vector holding -rowmax to a compact FP32 [C]
// vector y[c] = input[c] * K - margin*scale, where K = lut_bn_mul * 0.5 *
// scale. The task loads the linear table inline before its DPU wake word.
void append_linear_bias_task(Program& program, const Buffer& input,
                             const Buffer& output, std::uint32_t c,
                             std::uint16_t lut_bn_mul, std::uint32_t scale,
                             std::int32_t offset);
// Convert an FP32 [C/4][H][W][4] intermediate to an FP16 [C/8][H][W][8]
// feature. `plane_rows` is the full plane height when the task covers a
// spatial row band (`h` then names the band's rows); zero means h is full.
void append_fp32_to_fp16_convert(Program& program,
                                 const Buffer& intermediate,
                                 std::uint64_t intermediate_address,
                                 const Buffer& output,
                                 std::uint64_t output_address, std::uint32_t h,
                                 std::uint32_t w, std::uint32_t n,
                                 std::uint32_t plane_rows = 0);

// Device-side FP16 feature copy over [C/8][H*W][8] planes.  Offsets are byte
// offsets into the feature storage (multiples of 16) and the copied region
// holds `channels` channels (multiple of 8) of `width` pixels.
constexpr std::uint32_t kMaxCopyWidth = 8192u;
constexpr std::uint32_t kMaxCopyChannels = 4096u;
void append_feature_copy(Program& program, const Buffer& source,
                         std::uint64_t source_offset,
                         const Buffer& destination,
                         std::uint64_t destination_offset, std::uint32_t h,
                         std::uint32_t w, std::uint32_t channels);

// Gather one spatial row of a [C][H][1] Feature into a compact FP16 [C]
// vector using the feature-plane surface notch.
void append_feature_row_to_normal(Program& program,
                                  std::uint64_t feature_addr,
                                  std::uint32_t h, std::uint32_t c,
                                  std::uint32_t row, std::uint64_t dst_addr);

}  // namespace rknpu::arch::rk3588
