#include "rknpu/device.hpp"
#include "rknpu/error.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

float f16_to_f32(std::uint16_t half) {
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    const std::uint32_t exponent = (half >> 10) & 0x1fu;
    const std::uint32_t mantissa = half & 0x03ffu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            const float value = static_cast<float>(mantissa) / 1024.0f / 16384.0f;
            return sign ? -value : value;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float pattern_value(std::size_t index) {
    static const std::uint16_t patterns[] = {
        0x3c00, 0xbc00, 0x3555, 0xb555, 0x4000, 0xc000, 0x0000,
        0x8000, 0x03ff, 0x0400, 0x7bff, 0x3800, 0xb800};
    return f16_to_f32(patterns[index % (sizeof(patterns) / sizeof(patterns[0]))]);
}

std::uint16_t pattern_bits(std::size_t index) {
    static const std::uint16_t patterns[] = {
        0x3c00, 0xbc00, 0x3555, 0xb555, 0x4000, 0xc000, 0x0000,
        0x8000, 0x03ff, 0x0400, 0x7bff, 0x3800, 0xb800};
    return patterns[index % (sizeof(patterns) / sizeof(patterns[0]))];
}

std::size_t align4(std::size_t value) {
    return (value + 3u) & ~std::size_t{3};
}

bool test_feature_pack(rknpu::Device& device, unsigned c, unsigned h, unsigned w) {
    using rknpu::FeatureLayout;
    const std::size_t compact_pixels = static_cast<std::size_t>(h) * w;
    const std::size_t aligned_pixels = align4(compact_pixels);
    std::vector<float> nchw(static_cast<std::size_t>(c) * h * w);
    for (std::size_t i = 0; i < nchw.size(); ++i) nchw[i] = pattern_value(i);

    for (FeatureLayout layout : {FeatureLayout::Compact, FeatureLayout::Aligned}) {
        const std::size_t plane_pixels =
            layout == FeatureLayout::Compact ? compact_pixels : aligned_pixels;
        const std::vector<std::uint16_t> packed =
            device.pack_feature_nchw_fp32(nchw, c, h, w, layout);
        const std::size_t expected_size =
            static_cast<std::size_t>(c / 4) * plane_pixels * 4;
        if (packed.size() != expected_size) {
            std::printf("feature pack size mismatch c=%u h=%u w=%u\n", c, h, w);
            return false;
        }
        for (unsigned ch = 0; ch < c; ++ch) {
            for (unsigned y = 0; y < h; ++y) {
                for (unsigned x = 0; x < w; ++x) {
                    const std::size_t logical = (static_cast<std::size_t>(ch) * h + y) * w + x;
                    const std::size_t native =
                        (static_cast<std::size_t>(ch / 4) * plane_pixels +
                         static_cast<std::size_t>(y) * w + x) *
                            4 +
                        (ch % 4);
                    if (packed[native] != pattern_bits(logical)) {
                        std::printf("feature pack value mismatch c=%u h=%u w=%u ch=%u y=%u x=%u\n",
                                    c, h, w, ch, y, x);
                        return false;
                    }
                }
            }
            if (layout == FeatureLayout::Aligned &&
                compact_pixels != aligned_pixels) {
                for (std::size_t p = compact_pixels; p < aligned_pixels; ++p) {
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        const std::size_t idx =
                            (static_cast<std::size_t>(ch / 4) * plane_pixels + p) * 4 + lane;
                        if (packed[idx] != 0) {
                            std::printf("feature padding is non-zero c=%u h=%u w=%u\n", c, h, w);
                            return false;
                        }
                    }
                }
            }
        }
        const std::vector<float> unpacked =
            device.unpack_feature_to_nchw_fp32(packed, c, h, w, layout);
        if (unpacked.size() != nchw.size()) {
            std::printf("feature unpack size mismatch\n");
            return false;
        }
        for (std::size_t i = 0; i < nchw.size(); ++i) {
            if (std::fabs(unpacked[i] - nchw[i]) > 1e-6f) {
                std::printf("feature round-trip mismatch c=%u h=%u w=%u at %zu\n",
                            c, h, w, i);
                return false;
            }
        }
    }
    return true;
}

bool test_fp16_rounding(rknpu::Device& device) {
    using rknpu::FeatureLayout;
    const std::vector<float> src = {0.1f, -0.1f, 1.0f / 3.0f, 65504.0f};
    const float expected[] = {0.0999755859375f, -0.0999755859375f,
                              0.333251953125f, 65504.0f};
    const std::vector<std::uint16_t> packed =
        device.pack_feature_nchw_fp32(src, 4, 1, 1, FeatureLayout::Compact);
    const std::vector<float> unpacked =
        device.unpack_feature_to_nchw_fp32(packed, 4, 1, 1, FeatureLayout::Compact);
    for (std::size_t i = 0; i < 4; ++i) {
        if (std::fabs(unpacked[i] - expected[i]) > 1e-7f) {
            std::printf("fp16 rounding mismatch %zu: got %g expected %g\n",
                        i, unpacked[i], expected[i]);
            return false;
        }
    }
    return true;
}

bool test_dense_weight(rknpu::Device& device, unsigned n, unsigned c,
                       unsigned kernel) {
    const std::size_t taps = static_cast<std::size_t>(kernel) * kernel;
    const std::size_t count = static_cast<std::size_t>(n) * c * taps;
    std::vector<float> src(count);
    for (std::size_t i = 0; i < count; ++i) src[i] = pattern_value(i);
    const std::vector<std::uint16_t> packed =
        device.pack_conv_weight_fp16(src, n, c, kernel);
    if (packed.size() != count) {
        std::printf("dense weight size mismatch\n");
        return false;
    }
    for (unsigned nn = 0; nn < n; ++nn) {
        for (unsigned cc = 0; cc < c; ++cc) {
            for (unsigned tap = 0; tap < taps; ++tap) {
                const std::size_t logical =
                    (static_cast<std::size_t>(nn) * c + cc) * taps + tap;
                const std::size_t native =
                    (((static_cast<std::size_t>(nn / 8) * (c / 16) + cc / 16) * taps +
                      tap) *
                         8 +
                     (nn % 8)) *
                        16 +
                    (cc % 16);
                if (packed[native] != pattern_bits(logical)) {
                    std::printf("dense weight mapping mismatch n=%u c=%u k=%u\n",
                                n, c, kernel);
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_depthwise_weight(rknpu::Device& device, unsigned c, unsigned kernel) {
    const std::size_t taps = static_cast<std::size_t>(kernel) * kernel;
    const std::size_t count = static_cast<std::size_t>(c) * taps;
    std::vector<float> src(count);
    for (std::size_t i = 0; i < count; ++i) src[i] = pattern_value(i);
    const std::vector<std::uint16_t> packed =
        device.pack_depthwise_weight_fp16(src, c, kernel);
    for (unsigned cc = 0; cc < c; ++cc) {
        for (unsigned tap = 0; tap < taps; ++tap) {
            const std::size_t logical = static_cast<std::size_t>(cc) * taps + tap;
            const std::size_t native =
                (static_cast<std::size_t>(cc / 16) * taps + tap) * 16 + (cc % 16);
            if (packed[native] != pattern_bits(logical)) {
                std::printf("depthwise weight mapping mismatch c=%u k=%u\n", c, kernel);
                return false;
            }
        }
    }
    return true;
}

bool test_matmul_weight(rknpu::Device& device, unsigned k, unsigned n) {
    const std::size_t count = static_cast<std::size_t>(k) * n;
    std::vector<float> src(count);
    for (std::size_t i = 0; i < count; ++i) src[i] = pattern_value(i);
    const std::vector<std::uint16_t> packed =
        device.pack_matmul_weight_fp16(src, k, n);
    for (unsigned kk = 0; kk < k; ++kk) {
        for (unsigned nn = 0; nn < n; ++nn) {
            const std::size_t logical = static_cast<std::size_t>(kk) * n + nn;
            const std::size_t native =
                (static_cast<std::size_t>(nn / 8) * (k / 16) + kk / 16) * 8 * 16 +
                (nn % 8) * 16 + (kk % 16);
            if (packed[native] != pattern_bits(logical)) {
                std::printf("matmul weight mapping mismatch k=%u n=%u\n", k, n);
                return false;
            }
        }
    }
    return true;
}

template <typename Fn>
bool expect_error(rknpu::ErrorCode code, Fn&& fn) {
    try {
        fn();
    } catch (const rknpu::Error& error) {
        return error.code() == code;
    }
    return false;
}

}  // namespace

int main() {
    try {
        using rknpu::Device;
        using rknpu::Error;
        using rknpu::ErrorCode;
        using rknpu::FeatureLayout;
        Device device;
        try {
            device = Device::open();
        } catch (const Error& error) {
            if (error.code() == ErrorCode::DeviceNotFound ||
                error.code() == ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk356x(device); skipped) {
            return skipped;
        }
        bool ok = true;
        ok = test_feature_pack(device, 16, 5, 5) && ok;
        ok = test_feature_pack(device, 32, 3, 7) && ok;
        ok = test_feature_pack(device, 16, 4, 4) && ok;
        ok = test_fp16_rounding(device) && ok;
        ok = test_dense_weight(device, 16, 32, 3) && ok;
        ok = test_dense_weight(device, 8, 16, 1) && ok;
        ok = test_depthwise_weight(device, 32, 3) && ok;
        ok = test_matmul_weight(device, 64, 32) && ok;

        const std::vector<float> short_src(3, 1.0f);
        ok = expect_error(ErrorCode::InvalidArgument, [&] {
                 device.pack_feature_nchw_fp32(short_src, 4, 1, 1,
                                               FeatureLayout::Compact);
             }) && ok;
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 device.pack_feature_nchw_fp32(std::vector<float>(6, 1.0f), 6,
                                               1, 1, FeatureLayout::Compact);
             }) && ok;
        const std::vector<float> weight_src(16 * 8, 1.0f);
        // N=4 and C=8 are now accepted and padded to N=8/C=16. N=12 is not.
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 device.pack_conv_weight_fp16(weight_src, 12, 16, 1);
             }) && ok;
        ok = expect_error(ErrorCode::InvalidArgument, [&] {
                 device.pack_conv_weight_fp16(std::vector<float>(3, 1.0f), 8,
                                              16, 1);
             }) && ok;
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 device.pack_depthwise_weight_fp16(
                     std::vector<float>(24, 1.0f), 24, 1);
             }) && ok;
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 device.pack_matmul_weight_fp16(std::vector<float>(8 * 8, 1.0f), 8,
                                                8);
             }) && ok;
        if (!ok) return 1;
        std::printf("layout/weight packing API: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "layout/weight packing test failed: %s\n", error.what());
        return 1;
    }
}
