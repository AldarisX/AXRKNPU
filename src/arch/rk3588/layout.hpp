// layout.hpp - RK3588 host-side feature and weight layouts
#pragma once

#include "rknpu/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rknpu::arch::rk3588 {

// RK3588 FP16 feature storage uses C2=8 channel atoms:
//   [C/8][H][W][8]
// The RK3588 feature path has no plane tail padding, so Compact and Aligned
// describe the same physical storage.  This differs from RK356x's C2=4 plus
// align4(H*W) planes and is intentionally confined to this backend.
constexpr std::uint32_t kFeatureAtom = 8u;

std::size_t feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                  std::uint32_t w, FeatureLayout layout);
std::size_t compact_c3_storage_bytes(std::uint32_t h, std::uint32_t w);
std::size_t matmul_b_storage_bytes(std::uint32_t n, std::uint32_t k);
// Raw INT8 convolution layouts. The signed-int8 input feature uses C2=16
// with its input channel count padded to a 32-channel weight group; the raw
// INT32 output uses C2=4 with output channels padded to 32.
std::size_t int8_feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                       std::uint32_t w);
std::size_t int32_feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                        std::uint32_t w);
std::size_t int8_conv_weight_storage_bytes(std::uint32_t n, std::uint32_t c,
                                           std::uint32_t kernel);
std::vector<std::int8_t> pack_int8_feature_nchw(
    const std::vector<std::int8_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w);
std::vector<std::int8_t> pack_conv_weight_int8(
    const std::vector<std::int8_t>& src, std::uint32_t n, std::uint32_t c,
    std::uint32_t kernel);
std::vector<std::int32_t> unpack_int32_feature_nchw(
    const std::vector<std::int32_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w);
std::vector<std::uint16_t> pack_feature_nchw_fp32(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout);
std::vector<float> unpack_feature_to_nchw_fp32(
    const std::vector<std::uint16_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout);

// Normal [K][N] FP32 MatMul B weights -> RK3588 native FP16 layout
// [ceil(N/32)/16? padded N32][padded K32][16][32].
// Concretely, the destination is [Npad/16][Kpad/32][16][32], where both
// dimension pads are to 32 channels.  The hardware's weight atom is N0=16 and
// K0=32; padding to N32 matches the plain-matmul output-channel requirement.
std::vector<std::uint16_t> pack_matmul_weight_fp16(
    const std::vector<float>& src, std::uint32_t k, std::uint32_t n);

// Dense Conv2D weights: source NCHW FP32 [N][C][k][k] -> native FP16
// [tap][N][C] (tap = ky*k + kx).  C must be a multiple of the 8-channel
// feature atom.
std::vector<std::uint16_t> pack_conv_weight_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t c,
    std::uint32_t kernel);
// Depthwise Conv2D weights: source [C][1][k][k] -> native FP16 [tap][C].
std::vector<std::uint16_t> pack_depthwise_weight_fp16(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t kernel);
// First-layer 3-channel compact input: NCHW FP32 [3][H][W] -> NHWC FP16
// [H][align8(W)][3] (row padded to the 8-pixel channel atom, zero filled).
std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
    const std::vector<float>& src, std::uint32_t h, std::uint32_t w);
// First-layer 3-channel weights: source [N][3][k][k] -> native FP16
// [tap][N][8] with input channels 3..7 zero padded.
std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t kernel);

}  // namespace rknpu::arch::rk3588
