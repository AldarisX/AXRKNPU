// encoders.hpp - private RK356x register encoders
#pragma once

#include "arch/machine.hpp"

namespace rknpu::arch::rk356x {

void encode_conv2d(Program& program, const Conv2dJob& job);
void encode_matmul(Program& program, const MatMulJob& job);
void encode_pool2d(Program& program, const Pool2dJob& job);
void encode_upsample(Program& program, const UpsampleJob& job);
void encode_concat(Program& program, const ConcatJob& job);
void encode_split(Program& program, const SplitJob& job);
void encode_elementwise(Program& program, const ElementwiseJob& job);
void encode_activation(Program& program, const ActivationJob& job);
void encode_softmax(Program& program, const SoftmaxJob& job);
void encode_matmul_b_pack(Program& program, const MatMulBPackJob& job);

void encode_layout_transform(Program& program, const LayoutTransformJob& job);
void encode_feature_transpose(Program& program, const FeatureTransposeJob& job);

std::vector<std::uint16_t> pack_feature_nchw_fp32(
    const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
    FeatureLayout layout);
std::vector<float> unpack_feature_to_nchw_fp32(
    const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h,
    uint32_t w, FeatureLayout layout);
std::vector<std::uint16_t> pack_conv_weight_fp16(
    const std::vector<float>& src, uint32_t n, uint32_t c, uint32_t kernel);
std::vector<std::uint16_t> pack_depthwise_weight_fp16(
    const std::vector<float>& src, uint32_t c, uint32_t kernel);
std::vector<std::uint16_t> pack_matmul_weight_fp16(
    const std::vector<float>& src, uint32_t k, uint32_t n);
std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
    const std::vector<float>& src, uint32_t h, uint32_t w);
std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
    const std::vector<float>& src, uint32_t n, uint32_t kernel);
std::size_t feature_storage_bytes(
    uint32_t c, uint32_t h, uint32_t w, FeatureLayout layout);
std::size_t compact_c3_storage_bytes(uint32_t h, uint32_t w);
std::size_t matmul_b_storage_bytes(uint32_t n, uint32_t k);

}  // namespace rknpu::arch::rk356x
