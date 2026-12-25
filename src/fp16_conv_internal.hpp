// fp16_conv_internal.hpp - development entry points for dense FP16 convolution
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"
#include "rknpu/types.hpp"

#include <cstdint>

namespace rknpu::detail {

// Dense square-kernel convolution, dilation 1. One task
// is emitted; the caller must ensure the geometry fits CBUF. The buffers use
// the internal layouts documented in docs/register-atlas.md:
//   input  [C/4][H][W][4] FP16
//   weight [N/8][C/16][tap][N0=8][C0=16] FP16
//   output [N/4][Hout][Wout][4] FP16
// C must be a multiple of 16, N a multiple of 8. The optional bias is one
// FP32 value per output channel. Tiling and compact channel tails are not part
// of this entry point yet.
void encode_fp16_conv2d(Program& program, const Buffer& input,
                        const Buffer& native_weight, const Buffer& output,
                        uint32_t h, uint32_t w, uint32_t c, uint32_t n,
                        uint32_t kernel, uint32_t stride, uint32_t pad_top,
                        uint32_t pad_bottom, uint32_t pad_left,
                        uint32_t pad_right, const Buffer* bias = nullptr,
                        FeatureLayout input_layout = FeatureLayout::Compact);

// Dense convolution followed by SiLU. The output stays FP16; the backend may
// use intermediate device buffers and additional tasks. Currently dense only.
void encode_fp16_conv2d_silu(Program& program, const Buffer& input,
                             const Buffer& native_weight, const Buffer& output,
                             uint32_t h, uint32_t w, uint32_t c, uint32_t n,
                             uint32_t kernel, uint32_t stride, uint32_t pad_top,
                             uint32_t pad_bottom, uint32_t pad_left,
                             uint32_t pad_right,
                             const Buffer* bias = nullptr,
                             FeatureLayout input_layout = FeatureLayout::Compact);

// Depthwise convolution (one output channel per input channel). Weight
// layout is [C/16][tap][C0=16] FP16; input/output layouts match the dense
// convolution above. C must be a multiple of 16. Optional bias uses the same
// one-FP32-per-channel form.
void encode_fp16_depthwise_conv2d(Program& program, const Buffer& input,
                                  const Buffer& native_weight,
                                  const Buffer& output, uint32_t h, uint32_t w,
                                  uint32_t c, uint32_t kernel, uint32_t stride,
                                  uint32_t pad_top, uint32_t pad_bottom,
                                  uint32_t pad_left, uint32_t pad_right,
                                  const Buffer* bias = nullptr,
                                  FeatureLayout input_layout = FeatureLayout::Compact);

// Depthwise convolution followed by SiLU. Weight layout is
// [C/16][tap][C0=16] FP16; output stays FP16.
void encode_fp16_depthwise_conv2d_silu(Program& program, const Buffer& input,
                                       const Buffer& native_weight,
                                       const Buffer& output, uint32_t h,
                                       uint32_t w, uint32_t c, uint32_t kernel,
                                       uint32_t stride, uint32_t pad_top,
                                       uint32_t pad_bottom, uint32_t pad_left,
                                       uint32_t pad_right,
                                       const Buffer* bias = nullptr,
                                       FeatureLayout input_layout = FeatureLayout::Compact);

}  // namespace rknpu::detail
