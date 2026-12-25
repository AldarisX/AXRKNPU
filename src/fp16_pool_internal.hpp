// fp16_pool_internal.hpp - development entry point for FP16 MaxPool
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"

#include <cstdint>

namespace rknpu::detail {

// FP16 MaxPool over C2=4 planar buffers. The input plane stride is
// align4(H*W) pixels and the output plane stride is align4(Hout*Wout) pixels.
// C must be a multiple of 16. Padding values are ignored (treated as -inf).
void encode_fp16_maxpool2d(Program& program, const Buffer& input,
                           const Buffer& output, uint32_t h, uint32_t w,
                           uint32_t c, uint32_t kernel_h, uint32_t kernel_w,
                           uint32_t stride_h, uint32_t stride_w,
                           uint32_t pad_top, uint32_t pad_bottom,
                           uint32_t pad_left, uint32_t pad_right);

}  // namespace rknpu::detail
