// fp16_matmul_internal.hpp - development entry point for the FP16 matrix path
#pragma once

#include "rknpu/device.hpp"
#include "rknpu/program.hpp"

#include <cstdint>

namespace rknpu::detail {

// Low-level encoder. A is either a contiguous normal [M,K] FP16 matrix or,
// with a_native=true, native-A [K/4][M][4] FP16 (feature [C=K,H=M,W=1]).
// B is the native [N/8][K/16][8][16] FP16 layout. The result is an FP16
// Feature [C=N,H=M,W=1] ([N/4][align4(M)][4]) holding (A*B)^T; there is no
// FP32 matrix output path.
void encode_fp16_matmul(Program& program, const Buffer& input,
                        const Buffer& native_weight, const Buffer& output,
                        uint32_t m, uint32_t k, uint32_t n,
                        bool a_native = false);

}  // namespace rknpu::detail
