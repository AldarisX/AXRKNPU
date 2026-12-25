// fp16_upsample_internal.hpp - development entry point for FP16 nearest upsample
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"

#include <cstdint>

namespace rknpu::detail {

// Nearest-neighbor 2x upsample over C2=4 planar buffers.
// Input layout:  [C/4][align4(H*W)][4] FP16
// Output layout: [C/4][4*H*W][4] FP16
// C must be a multiple of 4. Only the 2x nearest-neighbor mode is implemented.
void encode_fp16_upsample2x(Program& program, const Buffer& input,
                            const Buffer& output, uint32_t h, uint32_t w,
                            uint32_t c);

}  // namespace rknpu::detail
