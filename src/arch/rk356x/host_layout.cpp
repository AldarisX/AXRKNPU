#include "arch/rk356x/encoders.hpp"

#include "rknpu/error.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk356x {

namespace {

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        if (mantissa == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
        std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13);
        if (payload == 0) payload = 1;
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    const int new_exponent = static_cast<int>(exponent) - 127 + 15;
    if (new_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (new_exponent <= 0) {
        if (new_exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - new_exponent;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway ||
            (remainder == halfway && (half_mantissa & 1u) != 0)) {
            ++half_mantissa;
        }
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }
    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (half_mantissa & 1u) != 0)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            if (new_exponent + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            }
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint32_t>(new_exponent + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(new_exponent) << 10) | half_mantissa);
}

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

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

std::uint64_t checked_product(std::uint64_t a, std::uint64_t b,
                              const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(what) + " size overflows");
    }
    return a * b;
}

}  // namespace


std::size_t feature_storage_bytes(
    std::uint32_t c, std::uint32_t h, std::uint32_t w,
    FeatureLayout layout) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature storage dimensions must be non-zero");
    }
    if (c % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK356x feature layout requires C % 4 == 0");
    }
    if (layout != FeatureLayout::Compact && layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    const std::uint64_t compact_pixels =
        checked_product(h, w, "feature plane");
    const std::uint64_t plane_pixels = layout == FeatureLayout::Compact
        ? compact_pixels
        : ((compact_pixels + 3u) & ~std::uint64_t{3u});
    const std::uint64_t elements =
        checked_product(checked_product(c / 4u, plane_pixels, "feature layout"),
                        4u, "feature layout");
    const std::uint64_t bytes = checked_product(elements, 2u, "feature layout");
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "feature tensor storage exceeds the 32-bit BO limit");
    }
    return static_cast<std::size_t>(bytes);
}

std::vector<std::uint16_t> pack_feature_nchw_fp32(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature packing dimensions must be non-zero");
    }
    if (c % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK356x feature layout requires C % 4 == 0");
    }
    const std::uint64_t logical =
        checked_product(checked_product(c, h, "feature tensor"), w,
                        "feature tensor");
    if (src.size() != logical) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature packing source size does not match C*H*W");
    }
    const std::uint64_t compact_pixels =
        checked_product(h, w, "feature plane");
    if (compact_pixels > std::numeric_limits<std::uint32_t>::max() - 3u) {
        throw Error(ErrorCode::Unsupported, "feature plane is too large");
    }
    const std::uint64_t plane_pixels = layout == FeatureLayout::Compact
        ? compact_pixels
        : align4(static_cast<std::uint32_t>(compact_pixels));
    std::uint64_t dst_elements = 0;
    if (plane_pixels > std::numeric_limits<std::uint64_t>::max() / c ||
        checked_product(c / 4u, plane_pixels, "feature layout") >
            std::numeric_limits<std::size_t>::max() / 4u) {
        throw Error(ErrorCode::Unsupported, "feature layout is too large");
    }
    dst_elements = (c / 4u) * plane_pixels * 4u;
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(dst_elements), 0);
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t source =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                const std::size_t target =
                    (static_cast<std::size_t>(ch / 4u) * plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        4u +
                    (ch % 4u);
                dst[target] = f32_to_f16(src[source]);
            }
        }
    }
    return dst;
}

std::vector<float> unpack_feature_to_nchw_fp32(
    const std::vector<std::uint16_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature unpacking dimensions must be non-zero");
    }
    if (c % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK356x feature layout requires C % 4 == 0");
    }
    const std::uint64_t compact_pixels =
        checked_product(h, w, "feature plane");
    if (compact_pixels > std::numeric_limits<std::uint32_t>::max() - 3u) {
        throw Error(ErrorCode::Unsupported, "feature plane is too large");
    }
    const std::uint64_t plane_pixels = layout == FeatureLayout::Compact
        ? compact_pixels
        : align4(static_cast<std::uint32_t>(compact_pixels));
    const std::uint64_t expected =
        checked_product(checked_product(c / 4u, plane_pixels, "feature layout"),
                        4u, "feature layout");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "packed feature size does not match the requested layout");
    }
    std::vector<float> dst(checked_product(checked_product(c, h, "feature"),
                                           w, "feature"),
                           0.0f);
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t source =
                    (static_cast<std::size_t>(ch / 4u) * plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        4u +
                    (ch % 4u);
                const std::size_t target =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                dst[target] = f16_to_f32(src[source]);
            }
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_conv_weight_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t c,
    std::uint32_t kernel) {
    if (n == 0 || c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv weight packing dimensions must be non-zero");
    }
    if (!(n == 4u || n % 8u == 0) || !(c == 8u || c % 16u == 0)) {
        throw Error(ErrorCode::Unsupported,
                    "dense conv weight packing requires N%8==0 (or N==4) and C%16==0 (or C==8)");
    }
    // Low-channel tails used by YOLO's C3k2 (C=8 input) and YOLO26 Detect
    // (N=4 output) are zero-padded to the hardware atoms C16/N8. The runtime
    // consumes the padded layout; the matching backend wrapper pads the input
    // activation channels and slices the output channels on the NPU.
    const std::uint32_t cpad = (c == 8u) ? 16u : c;
    const std::uint32_t npad = (n == 4u) ? 8u : n;
    const std::uint64_t taps =
        checked_product(kernel, kernel, "conv kernel");
    const std::uint64_t expected =
        checked_product(checked_product(n, c, "conv weights"), taps,
                        "conv weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv weight source size does not match N*C*K*K");
    }
    const std::uint64_t target_elements =
        checked_product(checked_product(npad, cpad, "conv weights"), taps,
                        "conv weights");
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(target_elements), 0);
    for (std::uint32_t nn = 0; nn < n; ++nn) {
        for (std::uint32_t cc = 0; cc < c; ++cc) {
            for (std::uint32_t tap = 0; tap < taps; ++tap) {
                const std::size_t source =
                    (static_cast<std::size_t>(nn) * c + cc) * taps + tap;
                const std::size_t target =
                    (((static_cast<std::size_t>(nn / 8u) * (cpad / 16u) +
                       cc / 16u) *
                          taps +
                      tap) *
                     8u) *
                        16u +
                    (nn % 8u) * 16u + (cc % 16u);
                dst[target] = f32_to_f16(src[source]);
            }
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_depthwise_weight_fp16(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t kernel) {
    if (c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "depthwise weight packing dimensions must be non-zero");
    }
    if (c % 16u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "depthwise weight packing requires C % 16 == 0");
    }
    const std::uint64_t taps =
        checked_product(kernel, kernel, "depthwise kernel");
    const std::uint64_t expected =
        checked_product(c, taps, "depthwise weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "depthwise weight source size does not match C*K*K");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(expected), 0);
    for (std::uint32_t cc = 0; cc < c; ++cc) {
        for (std::uint32_t tap = 0; tap < taps; ++tap) {
            const std::size_t source =
                static_cast<std::size_t>(cc) * taps + tap;
            const std::size_t target =
                (static_cast<std::size_t>(cc / 16u) * taps + tap) * 16u +
                (cc % 16u);
            dst[target] = f32_to_f16(src[source]);
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_matmul_weight_fp16(
    const std::vector<float>& src, std::uint32_t k, std::uint32_t n) {
    if (k == 0 || n == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "matmul weight packing dimensions must be non-zero");
    }
    if (k % 16u != 0 || n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "matmul weight packing requires K % 16 == 0 and N % 8 == 0");
    }
    const std::uint64_t expected =
        checked_product(k, n, "matmul weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "matmul weight source size does not match K*N");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(expected), 0);
    for (std::uint32_t kk = 0; kk < k; ++kk) {
        for (std::uint32_t nn = 0; nn < n; ++nn) {
            const std::size_t source =
                static_cast<std::size_t>(kk) * n + nn;
            const std::size_t target =
                (static_cast<std::size_t>(nn / 8u) * (k / 16u) + kk / 16u) *
                    8u * 16u +
                (nn % 8u) * 16u + (kk % 16u);
            dst[target] = f32_to_f16(src[source]);
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
    const std::vector<float>& src, std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 packing dimensions must be non-zero");
    }
    const std::uint64_t logical = checked_product(checked_product(3, h, "compact input"), w,
                                                  "compact input");
    if (src.size() != logical) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 source size does not match 3*H*W");
    }
    // The compact CNA reader advances by whole 4-lane groups: a row holds
    // ceil(3*W/4) groups of four elements. This equals align4(W)*3 only when
    // the padded align4(W) happens to make 3*W a multiple of 4.
    const std::uint64_t row_elements =
        static_cast<std::uint64_t>((3u * w + 3u) / 4u) * 4u;
    const std::uint64_t total = checked_product(h, row_elements, "compact input");
    if (total > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        throw Error(ErrorCode::Unsupported, "compact C=3 input is too large");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(total), 0);
    for (std::uint32_t hh = 0; hh < h; ++hh) {
        for (std::uint32_t ww = 0; ww < w; ++ww) {
            for (std::uint32_t cc = 0; cc < 3; ++cc) {
                const std::size_t source =
                    (static_cast<std::size_t>(cc) * h + hh) * w + ww;
                const std::size_t target =
                    static_cast<std::size_t>(hh) * row_elements + ww * 3u + cc;
                dst[target] = f32_to_f16(src[source]);
            }
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t kernel) {
    if (n == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 weight packing dimensions must be non-zero");
    }
    if (n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "compact C=3 weight packing requires N % 8 == 0");
    }
    const std::uint64_t taps = checked_product(kernel, kernel, "compact kernel");
    const std::uint64_t expected =
        checked_product(checked_product(n, 3u, "compact weights"), taps,
                        "compact weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 weight source size does not match N*3*K*K");
    }
    const std::uint64_t total = checked_product(taps, checked_product(n, 4u, "compact weights"), "compact weights");
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(total), 0);
    for (std::uint32_t tap = 0; tap < taps; ++tap) {
        for (std::uint32_t nn = 0; nn < n; ++nn) {
            for (std::uint32_t cc = 0; cc < 3; ++cc) {
                const std::size_t source =
                    (static_cast<std::size_t>(nn) * 3u + cc) * taps + tap;
                const std::size_t group =
                    (static_cast<std::size_t>(nn / 8u) * taps + tap) * 8u +
                    (nn % 8u);
                const std::size_t target = group * 4u + cc;
                dst[target] = f32_to_f16(src[source]);
            }
        }
    }
    return dst;
}


std::size_t compact_c3_storage_bytes(std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 packing dimensions must be non-zero");
    }
    const std::uint64_t row_elements =
        static_cast<std::uint64_t>((3u * w + 3u) / 4u) * 4u;
    const std::uint64_t elements =
        checked_product(h, row_elements, "compact input");
    const std::uint64_t bytes =
        checked_product(elements, sizeof(std::uint16_t), "compact input");
    return static_cast<std::size_t>(bytes);
}

std::size_t matmul_b_storage_bytes(std::uint32_t n, std::uint32_t k) {
    if (n == 0 || k == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack dimensions must be non-zero");
    }
    if (k % 16u != 0 || n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B pack requires K % 16 == 0 and N % 8 == 0");
    }
    if (k > 8192u || n > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B pack exceeds the current dimension limit");
    }
    const std::uint64_t elements = checked_product(n, k, "MatMul B pack");
    const std::uint64_t bytes =
        checked_product(elements, sizeof(std::uint16_t), "MatMul B pack");
    return static_cast<std::size_t>(bytes);
}

}  // namespace rknpu::arch::rk356x
