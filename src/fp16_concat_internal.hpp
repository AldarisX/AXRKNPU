// fp16_concat_internal.hpp - development entry points for FP16 Concat/Split
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"
#include "rknpu/types.hpp"

#include <cstdint>
#include <vector>

namespace rknpu::detail {

// Channel-axis concat over C2=4 planar buffers.
// Every input uses the compact [C_i/4][H*W][4] FP16 layout; output uses
// [sum(C_i)/4][align4(H*W)][4]. Each C_i must be a multiple of 16.
// When H*W is a multiple of 4 the compact and align4 plane strides coincide.
void encode_fp16_concat(Program& program,
                        const std::vector<const Buffer*>& inputs,
                        const std::vector<uint32_t>& input_channels,
                        const Buffer& output, uint32_t h, uint32_t w,
                        FeatureLayout input_layout = FeatureLayout::Compact);

// Channel-axis split over C2=4 planar buffers. The input uses the compact
// [C_in/4][H*W][4] layout; each output uses [C_out/4][align4(H*W)][4].
// The output channel counts must sum to input_channels and every count is a
// multiple of 16.
void encode_fp16_split(Program& program, const Buffer& input,
                       uint32_t input_channels,
                       const std::vector<const Buffer*>& outputs,
                       const std::vector<uint32_t>& output_channels,
                       uint32_t h, uint32_t w,
                       FeatureLayout input_layout = FeatureLayout::Compact);

}  // namespace rknpu::detail
