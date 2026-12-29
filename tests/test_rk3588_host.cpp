#include "arch/fp16.hpp"
#include "arch/rk3588/layout.hpp"
#include "arch/rk3588/matmul_regs.hpp"
#include "rknpu/error.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using rknpu::Error;
using rknpu::ErrorCode;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Fn>
void expect_error(ErrorCode code, Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const Error& error) {
        if (error.code() == code) return;
        throw std::runtime_error(std::string(message) + ": got " +
                                 error.what());
    }
    throw std::runtime_error(std::string(message) + ": no error thrown");
}

std::uint32_t align_up(std::uint32_t value, std::uint32_t alignment) {
    return ((value + alignment - 1u) / alignment) * alignment;
}

bool feq(float a, float b, float tolerance = 1e-3f) {
    return std::fabs(a - b) <= tolerance;
}

void test_feature_layout() {
    using namespace rknpu::arch;
    using namespace rknpu::arch::rk3588;
    using rknpu::FeatureLayout;
    constexpr std::uint32_t c = 16;
    constexpr std::uint32_t h = 5;
    constexpr std::uint32_t w = 3;
    const std::uint32_t plane = h * w;
    for (FeatureLayout layout : {FeatureLayout::Compact, FeatureLayout::Aligned}) {
        require(feature_storage_bytes(c, h, w, layout) ==
                    static_cast<std::size_t>(c) * plane * 2u,
                "RK3588 feature storage size");
        std::vector<float> src(static_cast<std::size_t>(c) * plane);
        for (std::size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.25f;
        }
        const std::vector<std::uint16_t> packed =
            pack_feature_nchw_fp32(src, c, h, w, layout);
        require(packed.size() ==
                    static_cast<std::size_t>(c / 8u) * plane * 8u,
                "RK3588 packed feature size");
        for (std::uint32_t ch = 0; ch < c; ++ch) {
            for (std::uint32_t y = 0; y < h; ++y) {
                for (std::uint32_t x = 0; x < w; ++x) {
                    const std::size_t logical =
                        (static_cast<std::size_t>(ch) * h + y) * w + x;
                    const std::size_t native =
                        (static_cast<std::size_t>(ch / 8u) * plane +
                         static_cast<std::size_t>(y) * w + x) *
                            8u +
                        (ch % 8u);
                    require(packed[native] == f32_to_f16(src[logical]),
                            "RK3588 feature C2=8 mapping");
                }
            }
        }
        const std::vector<float> unpacked =
            unpack_feature_to_nchw_fp32(packed, c, h, w, layout);
        require(unpacked.size() == src.size(), "RK3588 feature unpack size");
        for (std::size_t i = 0; i < src.size(); ++i) {
            require(feq(unpacked[i], src[i]), "RK3588 feature round-trip");
        }
    }
    // Non-multiple-of-8 logical channels (YOLO26 C=4 heads) use a padded
    // 8-channel atom and round-trip the logical C channels.
    require(rknpu::arch::rk3588::feature_storage_bytes(
                4, 4, 4, rknpu::FeatureLayout::Aligned) == 8u * 4u * 4u * 2u,
            "RK3588 C=4 padded feature storage");
    {
        std::vector<float> small(4u * 4u * 4u);
        for (std::size_t i = 0; i < small.size(); ++i)
            small[i] = static_cast<float>(i) * 0.25f;
        const std::vector<std::uint16_t> packed =
            rknpu::arch::rk3588::pack_feature_nchw_fp32(
                small, 4, 4, 4, rknpu::FeatureLayout::Aligned);
        require(packed.size() == 8u * 4u * 4u,
                "RK3588 C=4 packed feature size");
        for (std::size_t i = 0; i < packed.size(); ++i) {
            if ((i % 8u) >= 4u)
                require(packed[i] == 0, "RK3588 C=4 padded lanes are zero");
        }
        const std::vector<float> unpacked =
            rknpu::arch::rk3588::unpack_feature_to_nchw_fp32(
                packed, 4, 4, 4, rknpu::FeatureLayout::Aligned);
        require(unpacked.size() == small.size(), "RK3588 C=4 unpack size");
    }
    expect_error(ErrorCode::InvalidArgument, [] {
        const std::vector<std::uint16_t> short_bits(8, 0);
        (void)rknpu::arch::rk3588::unpack_feature_to_nchw_fp32(
            short_bits, 8, 2, 2, rknpu::FeatureLayout::Aligned);
    }, "RK3588 short feature rejection");
}

void test_weight_layout() {
    using namespace rknpu::arch;
    using namespace rknpu::arch::rk3588;
    constexpr std::uint32_t k = 64;
    constexpr std::uint32_t n = 48;  // Npad=64 exercises the N32 padding.
    const std::uint32_t kpad = align_up(k, 32);
    const std::uint32_t npad = align_up(n, 32);
    std::vector<float> src(static_cast<std::size_t>(k) * n);
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<float>(static_cast<int>(i % 13u) - 6) * 0.5f;
    }
    const std::vector<std::uint16_t> packed =
        pack_matmul_weight_fp16(src, k, n);
    require(packed.size() ==
                static_cast<std::size_t>(kpad) * npad,
            "RK3588 packed MatMul weight size");
    const std::uint32_t kb_count = kpad / 32u;
    for (std::uint32_t kk = 0; kk < k; ++kk) {
        for (std::uint32_t nn = 0; nn < n; ++nn) {
            const std::size_t source =
                static_cast<std::size_t>(kk) * n + nn;
            const std::size_t native =
                (static_cast<std::size_t>(nn / 16u) * kb_count + kk / 32u) *
                    16u * 32u +
                (nn % 16u) * 32u + (kk % 32u);
            require(packed[native] == f32_to_f16(src[source]),
                    "RK3588 MatMul weight N16/K32 mapping");
        }
    }
    // Padding N=[48,64) and K=[64,64) is zero-initialized; the last source
    // block at N-block 2 must not alias N-block 3.
    require(packed[2u * kb_count * 512u] ==
                f32_to_f16(src[32u]),
            "RK3588 MatMul weight N-block stride");
    for (std::uint32_t kk = 0; kk < kpad; ++kk) {
        for (std::uint32_t nn = 0; nn < npad; ++nn) {
            const std::size_t native =
                (static_cast<std::size_t>(nn / 16u) * kb_count + kk / 32u) *
                    16u * 32u +
                (nn % 16u) * 32u + (kk % 32u);
            if (kk >= k || nn >= n) {
                require(packed[native] == 0,
                        "RK3588 MatMul weight padding is non-zero");
            }
        }
    }
    require(packed.size() ==
                static_cast<std::size_t>(kpad) * npad,
            "RK3588 MatMul padded weight size");
    expect_error(ErrorCode::Unsupported, [] {
        const std::vector<float> short_weights(8 * 8, 1.0f);
        (void)rknpu::arch::rk3588::pack_matmul_weight_fp16(
            short_weights, 8, 8);
    }, "RK3588 MatMul weight alignment rejection");
}

std::uint32_t read_reg(const std::vector<std::uint64_t>& body,
                       std::uint64_t target, std::uint32_t offset,
                       bool last = true) {
    std::uint32_t value = 0;
    bool found = false;
    for (std::uint64_t word : body) {
        if ((word >> 48) == target && (word & 0xffffu) == offset) {
            value = static_cast<std::uint32_t>((word >> 16) & 0xffffffffu);
            found = true;
            if (!last) break;
        }
    }
    require(found, "RK3588 MatMul register not found");
    return value;
}

void test_matmul_regs() {
    using namespace rknpu::arch::rk3588;
    constexpr std::uint64_t kCna = 0x0201;
    constexpr std::uint64_t kCore = 0x0801;
    constexpr std::uint64_t kDpu = 0x1001;
    constexpr std::uint64_t kA = 0x100000;
    constexpr std::uint64_t kB = 0x200000;
    constexpr std::uint64_t kC = 0x300000;

    const MatMulTilePlan native_plan = plan_matmul(1100, 64, 32, true);
    require(native_plan.m_tile == 1022, "RK3588 native MatMul M tile");
    require(native_plan.tasks == 2, "RK3588 native MatMul task count");
    require(native_plan.plan_data_banks == 4,
            "RK3588 native MatMul data banks");
    const MatMulTilePlan normal_plan = plan_matmul(3000, 64, 32, false);
    require(normal_plan.m_tile == 1022, "RK3588 normal MatMul M tile");
    require(normal_plan.tasks == 3, "RK3588 normal MatMul task count");
    const MatMulTilePlan wide_k_plan = plan_matmul(8, 8192, 32, false);
    require(wide_k_plan.m_tile == 2, "RK3588 wide-K MatMul M tile");
    require(wide_k_plan.tasks == 4, "RK3588 wide-K MatMul task count");

    const std::vector<std::uint64_t> normal =
        build_matmul_body(4, 4, 64, 32, false, 1, kA, kB, kC);
    require(normal.size() == 108, "RK3588 normal MatMul body size");
    require(read_reg(normal, kCna, 0x1020) == ((1u << 16) | 4u),
            "RK3588 normal DATA_SIZE0");
    require(read_reg(normal, kCna, 0x1024) == ((63u << 16) | 64u),
            "RK3588 DATA_SIZE1");
    require(read_reg(normal, kCore, 0x3014) == (3u << 16),
            "RK3588 normal CORE_DATAOUT_SIZE_0");
    require(read_reg(normal, kCore, 0x3018) == 31u,
            "RK3588 CORE_DATAOUT_SIZE_1");
    require(read_reg(normal, kDpu, 0x4020) == kC,
            "RK3588 DPU destination");
    require(read_reg(normal, kDpu, 0x4024) == 4u * 16u,
            "RK3588 native-D destination stride");
    require(read_reg(normal, kDpu, 0x403c) == ((31u << 16) | 31u),
            "RK3588 output channel field");
    require(read_reg(normal, kDpu, 0x4084) == 0x10001u,
            "RK3588 FP16 output conversion");
    require(read_reg(normal, kCna, 0x1070) == kA,
            "RK3588 feature address");
    require(read_reg(normal, kCna, 0x1110) == kB,
            "RK3588 weight address");
    require((read_reg(normal, kCna, 0x100c) & (1u << 29)) != 0,
            "RK3588 normal group line offset");

    const std::vector<std::uint64_t> native_split =
        build_matmul_body(2, 10, 64, 32, true, 1, kA, kB, kC);
    require(native_split.size() == 108, "RK3588 native split body size");
    require(read_reg(native_split, kCna, 0x1020) == ((2u << 16) | 1u),
            "RK3588 native DATA_SIZE0");
    require(read_reg(native_split, kCore, 0x3014) == 1u,
            "RK3588 native CORE_DATAOUT_SIZE_0");
    require(read_reg(native_split, kCna, 0x107c) == 10u,
            "RK3588 native split DMA_CON1");
    require(read_reg(native_split, kCna, 0x1080) == 8u,
            "RK3588 native split DMA_CON2");
    require((read_reg(native_split, kCna, 0x100c) & (1u << 29)) != 0,
            "RK3588 native split group line offset");
    require(read_reg(native_split, kDpu, 0x40c0) == 10u * 32u,
            "RK3588 native-D surface add");

    expect_error(ErrorCode::Unsupported, [] {
        (void)rknpu::arch::rk3588::plan_matmul(8, 48, 32, false);
    }, "RK3588 normal K%32 rejection");
    expect_error(ErrorCode::Unsupported, [] {
        (void)rknpu::arch::rk3588::plan_matmul(8, 64, 12, false);
    }, "RK3588 N%8 rejection");
    // Native A allows K%16 (padded to 32 with zero weights) and N%8 (padded
    // through the output feature's tail), matching attention K=400/N=400.
    const MatMulTilePlan native_non32 =
        plan_matmul(8, 48, 16, true);
    require(native_non32.tasks == 1, "RK3588 native K%16/N%8 plan");
    const std::vector<std::uint64_t> padded =
        build_matmul_body(4, 4, 16, 16, true, 1, kA, kB, kC);
    require(read_reg(padded, kCna, 0x1024) == ((31u << 16) | 32u),
            "RK3588 native padded DATA_SIZE1");
    require(read_reg(padded, kDpu, 0x403c) == ((31u << 16) | 31u),
            "RK3588 N-padded output channel field");
}

}  // namespace

int main() {
    try {
        test_feature_layout();
        test_weight_layout();
        test_matmul_regs();
        std::printf("RK3588 host layout and MatMul register tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 host test failed: %s\n", error.what());
        return 1;
    }
}
