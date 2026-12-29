// matmul_regs.hpp - pure RK3588 FP16 MatMul geometry and register builder
#pragma once

#include <cstdint>
#include <vector>

namespace rknpu::arch::rk3588 {

struct MatMulTilePlan {
    std::uint32_t m_tile = 0;
    std::uint32_t tasks = 0;
    std::uint32_t plan_data_banks = 0;
};

// Plan the single-core, single-N-tile RK3588 MatMul task chain.  K and N must
// be multiples of 32; M may be tiled.  This helper is shared by the hardware
// encoder and the host-only register tests.
MatMulTilePlan plan_matmul(std::uint32_t m, std::uint32_t k, std::uint32_t n,
                           bool a_native);

// Build the 108-word plain-matmul task body for one M tile.  a_addr, b_addr
// and c_addr already include the tile offset and must lie in the 32-bit
// command window.  native_d is always used so the result is the canonical
// [N/8][M][8] RK3588 feature layout.
std::vector<std::uint64_t> build_matmul_body(
    std::uint32_t tile_m, std::uint32_t full_m, std::uint32_t k,
    std::uint32_t n, bool a_native, std::uint32_t plan_data_banks,
    std::uint64_t a_addr, std::uint64_t b_addr, std::uint64_t c_addr);

}  // namespace rknpu::arch::rk3588
