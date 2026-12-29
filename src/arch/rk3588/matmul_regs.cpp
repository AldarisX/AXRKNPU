#include "arch/rk3588/matmul_regs.hpp"

#include "registers.hpp"
#include "rknpu/error.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace rknpu::arch::rk3588 {

namespace {

using Word = std::uint64_t;

constexpr std::uint32_t kMinChannelTile = 32u;
constexpr std::uint32_t kCbufBanks = 12u;
constexpr std::uint32_t kCbufBankBytes = 32768u;
constexpr std::uint32_t kMaxM = 65535u;
constexpr std::uint32_t kMaxK = 8192u;
constexpr std::uint32_t kMaxN = 8192u;

std::uint32_t ceil_div(std::uint64_t value, std::uint32_t divisor) {
    return static_cast<std::uint32_t>((value + divisor - 1u) / divisor);
}

std::uint32_t clamp_u32(std::uint32_t value, std::uint32_t low,
                        std::uint32_t high) {
    return std::min(std::max(value, low), high);
}

void push(std::vector<Word>& body, std::uint64_t target,
          std::uint32_t offset, std::uint32_t value) {
    body.push_back(detail::encode_register(target, offset, value));
}

std::uint32_t align32(std::uint32_t value) {
    return (value + 31u) & ~31u;
}

std::uint32_t m_tile_for(std::uint32_t k, bool a_native) {
    const std::uint32_t align_in = a_native ? align32(k) : k;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(align_in) * 2u;
    std::uint64_t rows = 0;
    if (a_native) {
        // Native-A tasks budget four CBUF banks for A.  Keep an even number
        // of rows once two rows fit; the hardware's row count is 11 bits.
        rows = (4u * kCbufBankBytes) / row_bytes;
        rows = std::min<std::uint64_t>(rows, 1022u);
        if (rows >= 2u) rows &= ~std::uint64_t{1u};
    } else {
        // A normal-A task reserves the K*2*32-byte weight atom (at least two
        // banks) and uses the remaining banks for activation rows.
        const std::uint64_t atom_bytes = row_bytes * kMinChannelTile;
        std::uint32_t weight_banks = ceil_div(atom_bytes, kCbufBankBytes);
        weight_banks = clamp_u32(weight_banks, 2u, kCbufBanks - 1u);
        const std::uint32_t data_banks = kCbufBanks - weight_banks;
        rows = static_cast<std::uint64_t>(data_banks) * kCbufBankBytes /
               row_bytes;
        rows = std::min<std::uint64_t>(rows, 1022u);
    }
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(rows, 1u));
}

void validate_geometry(std::uint32_t m, std::uint32_t k, std::uint32_t n,
                       bool a_native) {
    if (m == 0 || k == 0 || n == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul dimensions must be non-zero");
    }
    if (m > kMaxM) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul M exceeds the initial verified-range limit");
    }
    // Native A lives in a feature buffer whose 32-channel tail padding
    // supplies the zero-padded K channels; normal A rows are contiguous and
    // cannot be padded without a repack.  N uses the packed weight's
    // align32(N) channels and the output feature's tail padding.
    const std::uint32_t k_align = a_native ? 16u : 32u;
    if (k % k_align != 0 || k > kMaxK) {
        throw Error(ErrorCode::Unsupported,
                    a_native ? "RK3588 MatMul native A requires K % 16 == 0 and K <= 8192"
                             : "RK3588 MatMul normal A requires K % 32 == 0 and K <= 8192");
    }
    if (n % 8u != 0 || n > kMaxN) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul requires N % 8 == 0 and N <= 8192");
    }
}

}  // namespace

MatMulTilePlan plan_matmul(std::uint32_t m, std::uint32_t k, std::uint32_t n,
                           bool a_native) {
    validate_geometry(m, k, n, a_native);
    const std::uint32_t m_tile = m_tile_for(k, a_native);
    const std::uint32_t plan_tile_m = std::min(m, m_tile);
    const std::uint32_t align_in = a_native ? align32(k) : k;
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(align_in) * 2u;
    std::uint32_t data_banks = ceil_div(
        static_cast<std::uint64_t>(plan_tile_m) * row_bytes, kCbufBankBytes);
    data_banks = clamp_u32(data_banks, 1u, kCbufBanks - 1u);
    MatMulTilePlan plan;
    plan.m_tile = m_tile;
    plan.tasks = ceil_div(m, m_tile);
    plan.plan_data_banks = data_banks;
    return plan;
}

std::vector<Word> build_matmul_body(
    std::uint32_t tile_m, std::uint32_t full_m, std::uint32_t k,
    std::uint32_t n, bool a_native, std::uint32_t plan_data_banks,
    std::uint64_t a_addr, std::uint64_t b_addr, std::uint64_t c_addr) {
    validate_geometry(full_m, k, n, a_native);
    if (tile_m == 0 || tile_m > full_m) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul tile height is invalid");
    }
    constexpr std::uint64_t kAddressLimit =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u;
    if (a_addr >= kAddressLimit || b_addr >= kAddressLimit ||
        c_addr >= kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul address is outside the 32-bit command window");
    }

    const std::uint32_t align_in = a_native ? align32(k) : k;
    const std::uint32_t align_out = align32(n);
    const std::uint32_t input_row_bytes = align_in * 2u;
    const std::uint32_t feature_grains = a_native ? 2u : tile_m + 1u;
    std::uint32_t data_banks = plan_data_banks;
    if (a_native) {
        data_banks = ceil_div(
            static_cast<std::uint64_t>(tile_m) * input_row_bytes,
            kCbufBankBytes);
        data_banks = clamp_u32(data_banks, 1u, kCbufBanks - 1u);
    }
    const bool native_a_split_m = a_native && tile_m < full_m;
    const std::uint32_t cna_conv1 =
        (2u << 4) | (2u << 7) |
        ((!a_native || native_a_split_m) ? (1u << 29) : 0u);
    const std::uint32_t data_size0 =
        a_native ? ((tile_m << 16) | 1u) : ((1u << 16) | tile_m);
    const std::uint32_t data_size1 =
        ((align_in - 1u) << 16) | align_in;
    const std::uint32_t data_size2 = a_native ? tile_m : 1u;
    const std::uint32_t cbuf1 =
        a_native ? ceil_div(static_cast<std::uint64_t>(tile_m) * align_in,
                            kMinChannelTile)
                 : ceil_div(align_in, kMinChannelTile);
    const std::uint32_t line_stride =
        4u * ceil_div(align_in, kMinChannelTile);
    const std::uint32_t dma_con1 =
        a_native ? (native_a_split_m ? full_m : 0x200u) : line_stride;
    const std::uint32_t dma_con2 =
        a_native ? (native_a_split_m
                        ? (full_m - tile_m)
                        : (0x10000000u - full_m * 3u))
                 : 0u;
    const std::uint32_t core_size0 =
        a_native ? (tile_m - 1u) : ((tile_m - 1u) << 16);
    const std::uint32_t dst_surf_stride = full_m * 16u;
    const std::uint32_t dst_w = tile_m - 1u;
    const std::uint32_t dst_h = 0u;
    const std::uint32_t wdma_size1 = (dst_h << 16) | dst_w;
    const std::uint32_t surface_add = full_m * 2u * 16u;
    const std::uint32_t input_row_bytes_by_out =
        input_row_bytes * align_out;
    if (input_row_bytes_by_out < input_row_bytes) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul weight size overflows");
    }

    std::vector<Word> body;
    body.reserve(108);
    push(body, detail::kTargetCna, 0x1040,
         ((kCbufBanks - data_banks) << 4) | data_banks);
    push(body, detail::kTargetCna, 0x1104, 0);
    push(body, detail::kTargetCna, 0x1100, 0);
    push(body, detail::kTargetCna, 0x100c, cna_conv1);
    push(body, detail::kTargetDpu, 0x4004, (1u << 3) | (1u << 2) | (1u << 1));
    push(body, detail::kTargetCna, 0x100c, cna_conv1);
    push(body, detail::kTargetCna, 0x1010, feature_grains << 4);
    push(body, detail::kTargetCna, 0x1014, (1u << 3) | 1u);
    push(body, detail::kTargetCna, 0x1020, data_size0);
    push(body, detail::kTargetCna, 0x1024, data_size1);
    push(body, detail::kTargetCna, 0x1028, data_size2);
    push(body, detail::kTargetCna, 0x102c, tile_m);
    push(body, detail::kTargetCna, 0x1030, input_row_bytes_by_out);
    push(body, detail::kTargetCna, 0x1034, input_row_bytes);
    push(body, detail::kTargetCna, 0x1038,
         (1u << 24) | (1u << 16) | align_out);
    push(body, detail::kTargetCna, 0x1040,
         ((kCbufBanks - data_banks) << 4) | data_banks);
    push(body, detail::kTargetCna, 0x1044, cbuf1);
    push(body, detail::kTargetCna, 0x104c, (1u << 3) | (1u << 1) | 1u);
    for (std::uint32_t offset = 0x1050; offset <= 0x105c; offset += 4u) {
        push(body, detail::kTargetCna, offset, 1u << 16);
    }
    push(body, detail::kTargetCna, 0x1060, 0);
    push(body, detail::kTargetCna, 0x1064, 0);
    push(body, detail::kTargetCna, 0x1068, 0);
    push(body, detail::kTargetCna, 0x1070, static_cast<std::uint32_t>(a_addr));
    push(body, detail::kTargetCna, 0x1074, 0);
    push(body, detail::kTargetCna, 0x1078, (15u << 16) | 15u);
    push(body, detail::kTargetCna, 0x107c, dma_con1);
    push(body, detail::kTargetCna, 0x1080, dma_con2);
    push(body, detail::kTargetCna, 0x1084, data_size0);
    push(body, detail::kTargetCna, 0x1088, align_in);
    push(body, detail::kTargetCna, 0x1100, 0);
    push(body, detail::kTargetCna, 0x1104, 0);
    push(body, detail::kTargetCna, 0x1110, static_cast<std::uint32_t>(b_addr));
    for (std::uint32_t offset = 0x1140; offset < 0x1180; offset += 4u) {
        push(body, detail::kTargetCna, offset, 0);
    }
    push(body, detail::kTargetCna, 0x1180, 0);
    push(body, detail::kTargetCna, 0x1184, 0);
    push(body, detail::kTargetCore, 0x3010, 2u << 8);
    push(body, detail::kTargetCore, 0x3014, core_size0);
    push(body, detail::kTargetCore, 0x3018, align_out - 1u);
    push(body, detail::kTargetCore, 0x301c, 0);
    push(body, detail::kTargetCore, 0x3030, 0);
    push(body, detail::kTargetDpu, 0x400c, (15u << 5) | (2u << 1));
    push(body, detail::kTargetDpu, 0x4010, 0x48000002u);
    push(body, detail::kTargetDpu, 0x4014, 0);
    push(body, detail::kTargetDpu, 0x4020, static_cast<std::uint32_t>(c_addr));
    push(body, detail::kTargetDpu, 0x4024, dst_surf_stride);
    push(body, detail::kTargetDpu, 0x4030, dst_w);
    push(body, detail::kTargetDpu, 0x4034, dst_h);
    push(body, detail::kTargetDpu, 0x4038, 0);
    push(body, detail::kTargetDpu, 0x403c,
         ((align_out - 1u) << 16) | (align_out - 1u));
    push(body, detail::kTargetDpu, 0x4040, 0x53u);
    push(body, detail::kTargetDpu, 0x4044, 0);
    push(body, detail::kTargetDpu, 0x4048, 0);
    push(body, detail::kTargetDpu, 0x404c, 0);
    push(body, detail::kTargetDpu, 0x4050, 0x126u);
    push(body, detail::kTargetDpu, 0x4054, 0);
    push(body, detail::kTargetDpu, 0x4058, align_out - 1u);
    push(body, detail::kTargetDpu, 0x405c, wdma_size1);
    push(body, detail::kTargetDpu, 0x4060, 0x53u);
    push(body, detail::kTargetDpu, 0x4064, 0);
    push(body, detail::kTargetDpu, 0x4068, 0);
    push(body, detail::kTargetDpu, 0x406c, 0);
    push(body, detail::kTargetDpu, 0x4070, 0x383u);
    push(body, detail::kTargetDpu, 0x4074, 0);
    push(body, detail::kTargetDpu, 0x4078, 1u);
    push(body, detail::kTargetDpu, 0x407c, 0);
    push(body, detail::kTargetDpu, 0x4080, 0);
    push(body, detail::kTargetDpu, 0x4084, (1u << 16) | 1u);
    push(body, detail::kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4u) {
        push(body, detail::kTargetDpu, offset, 0);
    }
    push(body, detail::kTargetDpu, 0x40c0, surface_add);
    push(body, detail::kTargetDpu, 0x40c4, 0);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4u) {
        push(body, detail::kTargetDpu, offset, 0);
    }
    if (body.size() != 108u) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 plain MatMul command body has an unexpected size");
    }
    return body;
}

}  // namespace rknpu::arch::rk3588
