// fp16_ew_internal.hpp - development entry points for FP16 elementwise ops
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"

#include <cstdint>

namespace rknpu::detail {

// Same-shape elementwise Add/Sub/Mul/Div/Max over C2=4 planar buffers. Inputs and output
// use [C/4][align4(H*W)][4] FP16; C must be a multiple of 16.
void encode_fp16_add(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c);
void encode_fp16_mul(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c);
void encode_fp16_sub(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c);
void encode_fp16_div(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c);
void encode_fp16_max(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c);

}  // namespace rknpu::detail
