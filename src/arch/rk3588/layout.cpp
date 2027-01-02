#include "arch/rk3588/layout.hpp"

#include "arch/fp16.hpp"
#include "rknpu/error.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk3588 {

constexpr std::uint32_t kInt8FeatureAtom = 16u;
constexpr std::uint32_t kInt8WeightGroup = 32u;
constexpr std::uint32_t kInt32FeatureAtom = 4u;

namespace {

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b,
                          const char* what) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(what) + " size overflows");
    }
    return a * b;
}

std::uint32_t align_up(std::uint32_t value, std::uint32_t alignment) {
    return ((value + alignment - 1u) / alignment) * alignment;
}

void require_feature_dimensions(std::uint32_t c, std::uint32_t h,
                                std::uint32_t w) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 feature dimensions must be non-zero");
    }
    // Logical channel counts may be any positive value; the C2=8 feature
    // store is padded up to the next 8-channel atom (e.g. YOLO26 box heads
    // with C=4).  Operators that process whole atoms keep their own %8 checks.
}

}  // namespace

std::size_t feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                  std::uint32_t w, FeatureLayout layout) {
    require_feature_dimensions(c, h, w);
    if (layout != FeatureLayout::Compact && layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    // Both layouts have the same plane stride on RK3588: the hardware C2=8
    // feature store is addressed without a plane tail.  C2 atoms themselves
    // are exact because C is a multiple of 8.
    const std::uint64_t compact_pixels =
        checked_mul(h, w, "RK3588 feature plane");
    const std::uint32_t padded_c = align_up(c, kFeatureAtom);
    const std::uint64_t elements =
        checked_mul(padded_c, compact_pixels, "RK3588 feature tensor");
    const std::uint64_t bytes =
        checked_mul(elements, sizeof(std::uint16_t), "RK3588 feature tensor");
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature tensor exceeds the 32-bit BO limit");
    }
    return static_cast<std::size_t>(bytes);
}

std::vector<std::uint16_t> pack_feature_nchw_fp32(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout) {
    require_feature_dimensions(c, h, w);
    if (layout != FeatureLayout::Compact && layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    const std::uint64_t plane_pixels =
        checked_mul(h, w, "RK3588 feature plane");
    const std::uint64_t logical =
        checked_mul(checked_mul(c, h, "RK3588 feature tensor"), w,
                    "RK3588 feature tensor");
    if (src.size() != logical) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 feature packing source size does not match C*H*W");
    }
    const std::uint32_t padded_c = align_up(c, kFeatureAtom);
    const std::uint64_t elements =
        checked_mul(padded_c, plane_pixels, "RK3588 feature tensor");
    if (elements > std::numeric_limits<std::size_t>::max() / 2u) {
        throw Error(ErrorCode::Unsupported, "RK3588 feature tensor is too large");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(elements), 0);
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t source =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                const std::size_t target =
                    (static_cast<std::size_t>(ch / kFeatureAtom) * plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        kFeatureAtom +
                    (ch % kFeatureAtom);
                dst[target] = f32_to_f16(src[source]);
            }
        }
    }
    return dst;
}

std::vector<float> unpack_feature_to_nchw_fp32(
    const std::vector<std::uint16_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w, FeatureLayout layout) {
    require_feature_dimensions(c, h, w);
    if (layout != FeatureLayout::Compact && layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    const std::uint64_t plane_pixels =
        checked_mul(h, w, "RK3588 feature plane");
    const std::uint32_t padded_c = align_up(c, kFeatureAtom);
    const std::uint64_t expected =
        checked_mul(padded_c, plane_pixels, "RK3588 feature tensor");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 packed feature size does not match C*H*W");
    }
    const std::uint64_t logical =
        checked_mul(checked_mul(c, h, "RK3588 feature tensor"), w,
                    "RK3588 feature tensor");
    std::vector<float> dst(static_cast<std::size_t>(logical), 0.0f);
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t source =
                    (static_cast<std::size_t>(ch / kFeatureAtom) * plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        kFeatureAtom +
                    (ch % kFeatureAtom);
                const std::size_t target =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                dst[target] = f16_to_f32(src[source]);
            }
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_matmul_weight_fp16(
    const std::vector<float>& src, std::uint32_t k, std::uint32_t n) {
    if (k == 0 || n == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul weight packing dimensions must be non-zero");
    }
    if (k % 16u != 0 || n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul weight packing requires K % 16 == 0 and N % 8 == 0");
    }
    const std::uint64_t expected = checked_mul(k, n, "RK3588 MatMul weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul weight source size does not match K*N");
    }
    const std::uint32_t kpad = align_up(k, 32u);
    const std::uint32_t npad = align_up(n, 32u);
    const std::uint64_t padded =
        checked_mul(kpad, npad, "RK3588 padded MatMul weights");
    if (padded > std::numeric_limits<std::size_t>::max() / 2u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 padded MatMul weights are too large");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(padded), 0);
    const std::uint32_t kb_count = kpad / 32u;
    for (std::uint32_t kk = 0; kk < k; ++kk) {
        for (std::uint32_t nn = 0; nn < n; ++nn) {
            const std::size_t source =
                static_cast<std::size_t>(kk) * n + nn;
            const std::size_t target =
                (static_cast<std::size_t>(nn / 16u) * kb_count + kk / 32u) *
                    16u * 32u +
                (nn % 16u) * 32u + (kk % 32u);
            dst[target] = f32_to_f16(src[source]);
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_conv_weight_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t c,
    std::uint32_t kernel) {
    if (n == 0 || c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 conv weight dimensions must be non-zero");
    }
    if (c % kFeatureAtom != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 conv weight packing requires C % 8 == 0");
    }
    if (n % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 conv weight packing requires N % 4 == 0 (N=" +
                        std::to_string(n) + ")");
    }
    const std::uint64_t taps =
        checked_mul(kernel, kernel, "RK3588 conv kernel");
    const std::uint64_t expected =
        checked_mul(checked_mul(n, c, "RK3588 conv weights"), taps,
                    "RK3588 conv weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 conv weight source size does not match N*C*K*K");
    }
    // Native layout: [N/16][C/32 groups][tap][16 N][Cchunk] with Cchunk =
    // min(32, remaining channels).  The convolutions in YOLO have C multiple
    // of 8, so the final C group may be narrower than 32.
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(expected), 0);
    std::size_t pos = 0;
    for (std::uint32_t ng = 0; ng * 16u < n; ++ng) {
        const std::uint32_t nbase = ng * 16u;
        const std::uint32_t nchunk = std::min<std::uint32_t>(16u, n - nbase);
        for (std::uint32_t cg = 0; cg * 32u < c; ++cg) {
            const std::uint32_t cbase = cg * 32u;
            const std::uint32_t chunk = std::min<std::uint32_t>(32u, c - cbase);
            for (std::uint32_t tap = 0; tap < taps; ++tap) {
                for (std::uint32_t nin = 0; nin < nchunk; ++nin) {
                    const std::uint32_t nn = nbase + nin;
                    for (std::uint32_t ci = 0; ci < chunk; ++ci) {
                        const std::uint32_t cc = cbase + ci;
                        const std::size_t source =
                            (static_cast<std::size_t>(nn) * c + cc) * taps + tap;
                        dst[pos++] = f32_to_f16(src[source]);
                    }
                }
            }
        }
    }
    if (pos != dst.size()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 conv weight packing produced an unexpected size");
    }
    return dst;
}

std::vector<std::uint16_t> pack_depthwise_weight_fp16(
    const std::vector<float>& src, std::uint32_t c, std::uint32_t kernel) {
    if (c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 depthwise weight dimensions must be non-zero");
    }
    if (c % kFeatureAtom != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 depthwise weight packing requires C % 8 == 0");
    }
    const std::uint64_t taps =
        checked_mul(kernel, kernel, "RK3588 depthwise kernel");
    const std::uint64_t expected =
        checked_mul(c, taps, "RK3588 depthwise weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 depthwise weight source size does not match C*K*K");
    }
    // Native layout: [C/32 groups][tap][Cchunk].  A final 24-channel
    // group is invalid on the depthwise hardware (the last group's tap
    // stride is misread and outputs become inf/garbage).  Pad only that
    // tail group to a full 32-channel atom with zero weights; the encoder
    // runs the tail as a 32-channel tile using a zero-padded input tail.
    // Other remainders keep the existing variable-chunk layout.
    if (c % 32u == 24u) {
        const std::uint32_t groups = (c + 31u) / 32u;
        std::vector<std::uint16_t> dst(
            static_cast<std::size_t>(groups) * 32u * taps, 0);
        std::size_t pos = 0;
        for (std::uint32_t cg = 0; cg < groups; ++cg) {
            const std::uint32_t cbase = cg * 32u;
            const std::uint32_t chunk = std::min<std::uint32_t>(32u, c - cbase);
            for (std::uint32_t tap = 0; tap < taps; ++tap) {
                for (std::uint32_t ci = 0; ci < 32u; ++ci) {
                    if (ci < chunk) {
                        const std::uint32_t cc = cbase + ci;
                        dst[pos++] = f32_to_f16(
                            src[static_cast<std::size_t>(cc) * taps + tap]);
                    } else {
                        dst[pos++] = 0u;
                    }
                }
            }
        }
        if (pos != dst.size()) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 depthwise weight packing produced an unexpected size");
        }
        return dst;
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(expected), 0);
    std::size_t pos = 0;
    for (std::uint32_t cg = 0; cg * 32u < c; ++cg) {
        const std::uint32_t cbase = cg * 32u;
        const std::uint32_t chunk = std::min<std::uint32_t>(32u, c - cbase);
        for (std::uint32_t tap = 0; tap < taps; ++tap) {
            for (std::uint32_t ci = 0; ci < chunk; ++ci) {
                const std::uint32_t cc = cbase + ci;
                dst[pos++] =
                    f32_to_f16(src[static_cast<std::size_t>(cc) * taps + tap]);
            }
        }
    }
    if (pos != dst.size()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 depthwise weight packing produced an unexpected size");
    }
    return dst;
}

std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
    const std::vector<float>& src, std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 dimensions must be non-zero");
    }
    const std::uint64_t expected =
        checked_mul(checked_mul(3u, h, "RK3588 compact C3"), w,
                    "RK3588 compact C3");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 source size does not match 3*H*W");
    }
    const std::uint32_t walign = align_up(w, kFeatureAtom);
    const std::uint64_t out =
        checked_mul(checked_mul(static_cast<std::uint64_t>(h), walign,
                                "RK3588 compact C3"),
                    3u, "RK3588 compact C3");
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(out), 0);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            for (std::uint32_t ch = 0; ch < 3; ++ch) {
                const std::size_t s =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                const std::size_t d =
                    (static_cast<std::size_t>(y) * walign + x) * 3 + ch;
                dst[d] = f32_to_f16(src[s]);
            }
        }
    }
    return dst;
}

std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
    const std::vector<float>& src, std::uint32_t n, std::uint32_t kernel) {
    if (n == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 weight dimensions must be non-zero");
    }
    if (n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 compact C3 weight packing requires N % 8 == 0");
    }
    const std::uint64_t taps =
        checked_mul(kernel, kernel, "RK3588 compact C3 kernel");
    const std::uint64_t expected =
        checked_mul(checked_mul(n, 3u, "RK3588 compact C3 weights"), taps,
                    "RK3588 compact C3 weights");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 weight source size does not match N*3*K*K");
    }
    const std::uint64_t out =
        checked_mul(checked_mul(n, 8u, "RK3588 compact C3 weights"), taps,
                    "RK3588 compact C3 weights");
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(out), 0);
    std::size_t pos = 0;
    for (std::uint32_t ng = 0; ng * 16u < n; ++ng) {
        const std::uint32_t nbase = ng * 16u;
        const std::uint32_t nchunk = std::min<std::uint32_t>(16u, n - nbase);
        for (std::uint32_t tap = 0; tap < taps; ++tap) {
            for (std::uint32_t nin = 0; nin < nchunk; ++nin) {
                const std::uint32_t nn = nbase + nin;
                for (std::uint32_t cc = 0; cc < 8u; ++cc) {
                    if (cc < 3u) {
                        const std::size_t s =
                            (static_cast<std::size_t>(nn) * 3u + cc) * taps + tap;
                        dst[pos] = f32_to_f16(src[s]);
                    }
                    ++pos;
                }
            }
        }
    }
    if (pos != dst.size()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 compact C3 weight packing produced an unexpected size");
    }
    return dst;
}

std::size_t compact_c3_storage_bytes(std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 dimensions must be non-zero");
    }
    const std::uint64_t walign = align_up(w, kFeatureAtom);
    const std::uint64_t elements = checked_mul(
        checked_mul(h, walign, "RK3588 compact C3"), 3u, "RK3588 compact C3");
    const std::uint64_t bytes =
        checked_mul(elements, sizeof(std::uint16_t), "RK3588 compact C3");
    return static_cast<std::size_t>(bytes);
}

std::size_t matmul_b_storage_bytes(std::uint32_t n, std::uint32_t k) {
    if (n == 0 || k == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul B pack dimensions must be non-zero");
    }
    if (k % 16u != 0 || n % 8u != 0 || k > 8192u || n > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul B pack requires K % 16 == 0, N % 8 == 0 and dimensions <= 8192");
    }
    const std::uint64_t npad = align_up(n, 32u);
    const std::uint64_t kpad = align_up(k, 32u);
    const std::uint64_t elements =
        checked_mul(npad, kpad, "RK3588 MatMul B pack");
    const std::uint64_t bytes =
        checked_mul(elements, sizeof(std::uint16_t), "RK3588 MatMul B pack");
    return static_cast<std::size_t>(bytes);
}


std::size_t int8_feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                       std::uint32_t w) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 feature dimensions must be non-zero");
    }
    const std::uint64_t elements =
        checked_mul(checked_mul(static_cast<std::uint64_t>(align_up(c, 32u)),
                                h, "RK3588 INT8 feature"),
                    w, "RK3588 INT8 feature");
    if (elements > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 feature exceeds the 32-bit BO limit");
    }
    return static_cast<std::size_t>(elements);
}

std::size_t int32_feature_storage_bytes(std::uint32_t c, std::uint32_t h,
                                        std::uint32_t w) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT32 feature dimensions must be non-zero");
    }
    const std::uint64_t elements =
        checked_mul(checked_mul(static_cast<std::uint64_t>(align_up(c, 32u)),
                                h, "RK3588 INT32 feature"),
                    w, "RK3588 INT32 feature");
    const std::uint64_t bytes =
        checked_mul(elements, sizeof(std::int32_t), "RK3588 INT32 feature");
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT32 feature exceeds the 32-bit BO limit");
    }
    return static_cast<std::size_t>(bytes);
}

std::size_t int8_conv_weight_storage_bytes(std::uint32_t n,
                                           std::uint32_t c,
                                           std::uint32_t kernel) {
    if (n == 0 || c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 conv weight dimensions must be non-zero");
    }
    const std::uint64_t taps = checked_mul(
        static_cast<std::uint64_t>(kernel), kernel, "RK3588 INT8 conv kernel");
    const std::uint64_t elements =
        checked_mul(checked_mul(static_cast<std::uint64_t>(align_up(n, 32u)),
                                align_up(c, 32u), "RK3588 INT8 conv weight"),
                    taps, "RK3588 INT8 conv weight");
    if (elements > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 conv weight exceeds the 32-bit BO limit");
    }
    return static_cast<std::size_t>(elements);
}

std::vector<std::int8_t> pack_int8_feature_nchw(
    const std::vector<std::int8_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 feature dimensions must be non-zero");
    }
    const std::uint64_t source_elements =
        checked_mul(checked_mul(c, h, "RK3588 INT8 feature"), w,
                    "RK3588 INT8 feature");
    if (src.size() != source_elements) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 feature source size does not match C*H*W");
    }
    const std::uint64_t storage = int8_feature_storage_bytes(c, h, w);
    std::vector<std::int8_t> dst(static_cast<std::size_t>(storage), 0);
    const std::uint64_t plane_pixels =
        checked_mul(h, w, "RK3588 INT8 feature plane");
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t source =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                const std::size_t target =
                    (static_cast<std::size_t>(ch / kInt8FeatureAtom) *
                         plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        kInt8FeatureAtom +
                    (ch % kInt8FeatureAtom);
                dst[target] = src[source];
            }
        }
    }
    return dst;
}

std::vector<std::int8_t> pack_conv_weight_int8(
    const std::vector<std::int8_t>& src, std::uint32_t n, std::uint32_t c,
    std::uint32_t kernel) {
    if (n == 0 || c == 0 || kernel == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 conv weight dimensions must be non-zero");
    }
    const std::uint64_t expected =
        checked_mul(checked_mul(checked_mul(n, c, "RK3588 INT8 conv weight"),
                                kernel, "RK3588 INT8 conv weight"),
                    kernel, "RK3588 INT8 conv weight");
    if (src.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 conv weight source size does not match N*C*K*K");
    }
    const std::uint64_t storage = int8_conv_weight_storage_bytes(n, c, kernel);
    std::vector<std::int8_t> dst(static_cast<std::size_t>(storage), 0);
    const std::uint32_t c_pad = align_up(c, kInt8WeightGroup);
    const std::uint32_t ic_groups = c_pad / kInt8WeightGroup;
    for (std::uint32_t oc = 0; oc < n; ++oc) {
        for (std::uint32_t ic = 0; ic < c; ++ic) {
            for (std::uint32_t ky = 0; ky < kernel; ++ky) {
                for (std::uint32_t kx = 0; kx < kernel; ++kx) {
                    const std::size_t source =
                        ((static_cast<std::size_t>(oc) * c + ic) * kernel + ky) *
                            kernel +
                        kx;
                    const std::size_t target =
                        ((((static_cast<std::size_t>(oc / kInt8WeightGroup) *
                                ic_groups +
                            ic / kInt8WeightGroup) *
                               kernel + ky) *
                              kernel + kx) *
                             kInt8WeightGroup * kInt8WeightGroup) +
                        (oc % kInt8WeightGroup) * kInt8WeightGroup +
                        (ic % kInt8WeightGroup);
                    dst[target] = src[source];
                }
            }
        }
    }
    return dst;
}

std::vector<std::int32_t> unpack_int32_feature_nchw(
    const std::vector<std::int32_t>& src, std::uint32_t c, std::uint32_t h,
    std::uint32_t w) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT32 feature dimensions must be non-zero");
    }
    const std::uint64_t packed_elements =
        checked_mul(checked_mul(static_cast<std::uint64_t>(align_up(c, 32u)),
                                h, "RK3588 INT32 feature"),
                    w, "RK3588 INT32 feature");
    if (src.size() != packed_elements) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT32 feature source size does not match padded C*H*W");
    }
    const std::uint64_t logical =
        checked_mul(checked_mul(c, h, "RK3588 INT32 feature"), w,
                    "RK3588 INT32 feature");
    std::vector<std::int32_t> dst(static_cast<std::size_t>(logical), 0);
    const std::uint64_t plane_pixels =
        checked_mul(h, w, "RK3588 INT32 feature plane");
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        for (std::uint32_t y = 0; y < h; ++y) {
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::size_t target =
                    (static_cast<std::size_t>(ch) * h + y) * w + x;
                const std::size_t source =
                    (static_cast<std::size_t>(ch / kInt32FeatureAtom) *
                         plane_pixels +
                     static_cast<std::uint64_t>(y) * w + x) *
                        kInt32FeatureAtom +
                    (ch % kInt32FeatureAtom);
                dst[target] = src[source];
            }
        }
    }
    return dst;
}

}  // namespace rknpu::arch::rk3588
