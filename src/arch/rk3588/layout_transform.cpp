// layout_transform.cpp - RK3588 DPU feature/normal layout transforms and
// device-side MatMul B packing.
//
// The RK3588 feature store is [C/8][H*W][8] FP16 with no plane padding, so a
// single 8-channel pixel is one 16-byte atom.  DPU-only copies can address a
// custom destination surface stride and notch while RDMA can gather one row
// across feature planes with its per-surface notch.  Those two knobs are
// enough to express both feature<->normal conversion and the native MatMul B
// layout without any extra intermediate buffers.

#include "arch/rk3588/encoders.hpp"

#include "arch/rk3588/layout.hpp"
#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

std::uint32_t align32(std::uint32_t value) {
    return (value + 31u) & ~31u;
}

std::uint64_t checked_base(const Buffer& buffer, const char* what) {
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("RK3588 ") + what + " buffer is not valid");
    }
    const std::uint64_t base = BufferAccess::dma_address(buffer);
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    if (base == 0 || base > kLimit) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " buffer is outside the 32-bit command window");
    }
    return base;
}

void require_at(const Buffer& buffer, std::uint64_t offset,
                std::uint64_t bytes, const char* what) {
    if (offset > buffer.size_bytes() ||
        bytes > buffer.size_bytes() - offset) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("RK3588 ") + what +
                        " buffer is smaller than its logical tensor");
    }
}

// Build one offline DPU pure-copy task with independent source (RDMA) and
// destination (DPU) cube geometry.  Offsets/notches are already in hardware
// register units.
RawTask make_transfer_task(std::uint32_t src, std::uint32_t dst,
                           std::uint32_t rw, std::uint32_t rh,
                           std::uint32_t rc, std::uint32_t line_notch,
                           std::uint32_t surf_notch,
                           std::uint32_t dw, std::uint32_t dh,
                           std::uint32_t dc, std::uint32_t dst_surf_stride,
                           std::uint32_t dst_notch,
                           std::uint32_t dst_surf_add,
                           std::uint32_t rdma_feature = 0x17849u) {
    RawTask task;
    task.op_idx = 2u;
    task.enable_mask = 0x18u;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = 0x18u;
    std::vector<std::uint64_t>& body = task.body;
    body.reserve(72);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };
    d(0x4004, 0xeu);
    r(0x5004, 0xeu);
    d(0x400c, 0x1e5u);
    d(0x4010, 0x48000002u);
    d(0x4014, 0u);
    d(0x4020, dst);
    d(0x4024, dst_surf_stride);
    d(0x4030, dw - 1u);
    d(0x4034, dh - 1u);
    d(0x4038, dst_notch);
    d(0x403c, ((dc - 1u) << 16) | (dc - 1u));
    d(0x4040, 0x53u);
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 2u);
    d(0x4054, 0u);
    d(0x4058, dc - 1u);
    d(0x405c, ((dh - 1u) << 16) | (dw - 1u));
    d(0x4060, 0x53u);
    d(0x4064, 0u);
    d(0x4068, 0u);
    d(0x406c, 0u);
    d(0x4070, 0x383u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, 0x10001u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, dst_surf_add);
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }
    r(0x500c, rw - 1u);
    r(0x5010, rh - 1u);
    r(0x5014, rc - 1u);
    r(0x5018, src);
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 1u);
    r(0x5038, 0u);
    r(0x5040, 0u);
    r(0x5044, rdma_feature);
    r(0x5048, line_notch);
    r(0x504c, surf_notch);
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, 0u);
    return task;
}

// Hardware DPU-only transpose (perm [0,1,3,2]: swap H and W, C stays one
// C2=8 atom).  Input and output are both viewed as cube layouts with C=8;
// the strided RDMA read walks the input one column at a time and the DPU
// writes the swapped cube.  For a Feature [C][T] this maps to a cubical
// C=8, H=C/8, W=T input and a C=8, H=T, W=C/8 output whose memory is the
// tightly packed normal [T][C].  The inverse direction uses the same task
// with the input cube H=T, W=C/8.
RawTask make_hw_transpose_task(std::uint32_t src, std::uint32_t dst,
                               std::uint32_t h, std::uint32_t w,
                               std::uint32_t dst_stride = 0u) {
    // The transpose task's cube extents are field-limited; W is known good
    // through 1024 and H through 512.  Larger shapes keep the per-token or
    // per-group fallback paths.
    if (h == 0u || w == 0u || h > 512u || w > 1024u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 DPU transpose geometry is out of range");
    }
    const std::uint64_t surf_notch64 =
        static_cast<std::uint64_t>(16u) * w * (h - 1u);
    if (surf_notch64 > 0x7fffffffull) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 DPU transpose surface notch is out of range");
    }
    const std::uint32_t lanes = 8u * w - 1u;
    const std::uint32_t notch_pair = lanes | (lanes << 16);
    const std::uint32_t out_stride = dst_stride != 0u ? dst_stride
                                                      : 16u * h;
    if (out_stride < 16u * h) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 DPU transpose destination stride is too small");
    }
    RawTask task;
    task.op_idx = 2u;
    task.enable_mask = 0x18u;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = 0x18u;
    std::vector<std::uint64_t>& body = task.body;
    body.reserve(72);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };
    d(0x4004, 0xeu);
    r(0x5004, 0xeu);
    d(0x400c, 0x1e5u);
    d(0x4010, 0x24000001u);
    d(0x4014, 0u);
    d(0x4020, dst);
    d(0x4024, out_stride);
    d(0x4030, 0u);
    d(0x4034, h - 1u);
    d(0x4038, 0u);
    d(0x403c, notch_pair);
    d(0x4040, 0x53u);
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 0x2u);
    d(0x4054, 0u);
    d(0x4058, ((w - 1u) << 16) | lanes);
    d(0x405c, h - 1u);
    d(0x4060, 0x53u);
    d(0x4064, 0u);
    d(0x4068, 0u);
    d(0x406c, 0u);
    d(0x4070, 0x383u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, 1u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, out_stride);
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }
    r(0x500c, 0u);
    r(0x5010, h - 1u);
    r(0x5014, lanes);
    r(0x5018, src);
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 1u);
    r(0x5038, 0u);
    r(0x5040, 0u);
    r(0x5044, 0xf821u);
    r(0x5048, (w - 1u) << 19);
    r(0x504c, static_cast<std::uint32_t>(-static_cast<std::int64_t>(surf_notch64)));
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, 0u);
    return task;
}

// Hardware DPU-only perm [0,2,3,1] (C = H = one 8-lane atom).  The input
// cube is [C=8][H=8][W=w] stored as 8 rows of w*8 elements; the transposed
// writer spreads each atom lane k to its own output plane at
// DST_SURF_STRIDE=16 bytes, so the result is [W][C][H] with H=8 lanes
// contiguous: a row-group transpose of an 8 x (8w) normal chunk into the
// 8-channel feature plane layout.
RawTask make_hw_channel_transpose_task(std::uint32_t src, std::uint32_t dst,
                                       std::uint32_t w) {
    if (w == 0u || w > 1024u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 DPU channel transpose geometry is out of range");
    }
    const std::uint32_t lanes = 8u * w - 1u;
    const std::uint32_t notch_pair = lanes | (lanes << 16);
    const std::uint64_t surf_notch64 = 16u * w * 7u;
    RawTask task;
    task.op_idx = 2u;
    task.enable_mask = 0x18u;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = 0x18u;
    std::vector<std::uint64_t>& body = task.body;
    body.reserve(72);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };
    d(0x4004, 0xeu);
    r(0x5004, 0xeu);
    d(0x400c, ((8u * w) << 9) | 0x1e5u);
    d(0x4010, 0x24000001u);
    d(0x4014, 0u);
    d(0x4020, dst);
    d(0x4024, 16u);
    d(0x4030, 0u);
    d(0x4034, 7u);
    d(0x4038, notch_pair);
    d(0x403c, notch_pair);
    d(0x4040, 0x53u);
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 0x080007feu);
    d(0x4054, 0u);
    d(0x4058, (1u << 27) | ((w - 1u) << 16) | lanes);
    d(0x405c, 0u);
    d(0x4060, 0x53u);
    d(0x4064, 0u);
    d(0x4068, 0u);
    d(0x406c, 0u);
    d(0x4070, 0x383u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, 1u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, 128u);
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }
    r(0x500c, 0u);
    r(0x5010, 7u);
    r(0x5014, lanes);
    r(0x5018, src);
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 1u);
    r(0x5038, 0u);
    r(0x5040, 0u);
    r(0x5044, 0xf821u);
    r(0x5048, (w - 1u) << 19);
    r(0x504c, static_cast<std::uint32_t>(-static_cast<std::int64_t>(surf_notch64)));
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, 0u);
    return task;
}

void append_contiguous_copy(Program& program, std::uint32_t src,
                            std::uint32_t dst, std::uint32_t elements) {
    // One 1x1 "feature" pixel with `elements` FP16 channels.
    RawTask task = make_transfer_task(src, dst, 1u, 1u, elements, 0u, 0u, 1u,
                                      1u, elements, 16u, 0u, 16u);
    ProgramAccess::append(program, std::move(task));
}

std::vector<std::uint16_t> diagonal_feature(std::uint32_t c) {
    // Native-A identity for feature transpose: identity matrix stored as
    // Feature [C][H=C][W=1]; the padded channel tail stays zero.
    const std::uint32_t cpad = align32(c);
    std::vector<std::uint16_t> data(
        static_cast<std::size_t>(cpad) * c, 0u);
    for (std::uint32_t k = 0; k < c; ++k) {
        const std::size_t offset =
            (static_cast<std::size_t>(k / 8u) * c + k) * 8u + (k % 8u);
        data[offset] = 0x3c00u;
    }
    return data;
}

}  // namespace

void append_feature_row_to_normal(Program& program,
                                  std::uint64_t feature_addr,
                                  std::uint32_t h, std::uint32_t c,
                                  std::uint32_t row, std::uint64_t dst_addr) {
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    if (feature_addr + 16u > kLimit || dst_addr + static_cast<std::uint64_t>(c) * 2u > kLimit ||
        row >= h) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature row gather address is outside the 32-bit window");
    }
    const std::uint32_t surf_notch = (h - 1u) * 16u;
    RawTask task = make_transfer_task(
        static_cast<std::uint32_t>(feature_addr + row * 16u),
        static_cast<std::uint32_t>(dst_addr), 1u, 1u, c, 0u, surf_notch,
        1u, 1u, c, 16u, 0u, 16u);
    ProgramAccess::append(program, std::move(task));
}

void encode_layout_transform(Program& program, const LayoutTransformJob& job) {
    if (job.feature == nullptr || job.normal == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 layout transform buffers are required");
    }
    if (job.c == 0 || job.t == 0 || job.c % 8u != 0 || job.c > 4096u ||
        job.t > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 layout transform requires C % 8 == 0, C <= 4096 and T <= 8192");
    }
    const Buffer& feature = *job.feature;
    const Buffer& normal = *job.normal;
    const std::uint64_t feature_bytes =
        static_cast<std::uint64_t>(job.c) * job.t * 2u;
    const std::uint32_t row_stride =
        job.direction == LayoutTransformDirection::FeatureToNormal &&
                job.normal_row_stride != 0u
            ? job.normal_row_stride
            : job.c;
    if (row_stride < job.c) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 layout normal row stride is smaller than C");
    }
    const std::uint64_t normal_bytes =
        job.direction == LayoutTransformDirection::FeatureToNormal
            ? static_cast<std::uint64_t>(row_stride) * job.t * 2u
            : feature_bytes;
    require_at(feature, 0, feature_bytes, "layout feature");
    require_at(normal, 0, normal_bytes, "layout normal");
    const std::uint64_t fbase = checked_base(feature, "layout feature");
    const std::uint64_t nbase = checked_base(normal, "layout normal");
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    if (fbase + feature_bytes > kLimit || nbase + normal_bytes > kLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 layout transform is outside the 32-bit window");
    }
    ProgramAccess::retain(program, feature);
    ProgramAccess::retain(program, normal);

    const std::uint32_t c = job.c;
    const std::uint32_t t = job.t;
    if (job.direction == LayoutTransformDirection::FeatureToNormal) {
        // The hardware transpose reads T as its cube W dimension, which is
        // limited to 1024; larger T keeps the per-token path.
        if (row_stride % 8u == 0u && row_stride <= 0x7fffffffu && t <= 1024u) {
            // View the feature as C=8, H=C/8, W=T and swap H/W with DPU-only
            // task(s).  Each task's output line stride is 2*row_stride bytes,
            // so a padded normal row keeps its tail untouched.  Large
            // transforms split the C/8 channel groups across the cores: a
            // chunk writes its columns of every output row with the full row
            // pitch, and its source is one contiguous feature slice.
            // Chunks over C/8 split the output columns across cores while
            // every chunk keeps the full destination row pitch.
            const std::uint32_t dst_stride = 2u * row_stride;
            const std::uint32_t groups = c / 8u;
            const std::uint64_t bytes =
                static_cast<std::uint64_t>(c) * t * 2u;
            std::uint32_t chunks = 1u;
            if (groups >= 3u && bytes >= 128u * 1024u &&
                ProgramAccess::can_begin_parallel(program)) {
                chunks = std::min<std::uint32_t>(3u, groups);
            }
            if (chunks > 1u) {
                ParallelScope parallel(program);
                std::uint32_t g0 = 0;
                for (std::uint32_t i = 0; i < chunks; ++i) {
                    const std::uint32_t ng = groups / chunks +
                        (i < groups % chunks ? 1u : 0u);
                    const std::uint64_t src =
                        fbase + static_cast<std::uint64_t>(g0) * t * 16u;
                    const std::uint64_t dst =
                        nbase + static_cast<std::uint64_t>(g0) * 16u;
                    RawTask task = make_hw_transpose_task(
                        static_cast<std::uint32_t>(src),
                        static_cast<std::uint32_t>(dst), ng, t, dst_stride);
                    ProgramAccess::append(program, std::move(task));
                    g0 += ng;
                }
            } else {
                RawTask task = make_hw_transpose_task(
                    static_cast<std::uint32_t>(fbase),
                    static_cast<std::uint32_t>(nbase), groups, t, dst_stride);
                ProgramAccess::append(program, std::move(task));
            }
        } else {
            // Padded normal rows keep the per-token path: RDMA gathers the
            // token's C channels across all feature planes (surface notch
            // skips T-1 other pixels), DPU writes C contiguous FP16 values
            // into the normal row.
            const std::uint32_t surf_notch = (t - 1u) * 16u;
            std::unique_ptr<ParallelScope> parallel;
            if (t > 1u) parallel = std::make_unique<ParallelScope>(program);
            for (std::uint32_t token = 0; token < t; ++token) {
                RawTask task = make_transfer_task(
                    static_cast<std::uint32_t>(fbase + token * 16u),
                    static_cast<std::uint32_t>(nbase + token * row_stride * 2u),
                    1u, 1u, c, 0u, surf_notch,
                    1u, 1u, c, 16u, 0u, 16u);
                ProgramAccess::append(program, std::move(task));
            }
        }
    } else if (job.direction == LayoutTransformDirection::NormalToFeature) {
        if (t <= 512u) {
            // The inverse is the same H/W swap: view normal [T][C] as C=8,
            // H=T, W=C/8 and write the feature cube C=8, H=C/8, W=T.
            RawTask task = make_hw_transpose_task(
                static_cast<std::uint32_t>(nbase),
                static_cast<std::uint32_t>(fbase), t, c / 8u);
            ProgramAccess::append(program, std::move(task));
        } else {
            // One task per 8-channel group for large T: RDMA reads T rows of
            // that group's 16-byte atom from the normal rows (line notch skips
            // the remaining C-8 channels of each row); DPU writes the
            // contiguous feature plane.
            const std::uint32_t groups = c / 8u;
            const std::uint32_t skip_line = (groups - 1u) << 19;
            std::unique_ptr<ParallelScope> parallel;
            if (groups > 1u) parallel = std::make_unique<ParallelScope>(program);
            for (std::uint32_t g = 0; g < groups; ++g) {
                RawTask task = make_transfer_task(
                    static_cast<std::uint32_t>(nbase + g * 16u),
                    static_cast<std::uint32_t>(fbase + g * t * 16u),
                    1u, t, 8u, skip_line, 0u,
                    t, 1u, 8u, t * 16u, 0u, t * 16u);
                ProgramAccess::append(program, std::move(task));
            }
        }
    } else {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 layout transform direction is invalid");
    }
}

void encode_feature_transpose(Program& program, const FeatureTransposeJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 feature transpose buffers are required");
    }
    if (job.c == 0 || job.t == 0 || job.c > 4096u || job.t > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature transpose dimensions are out of range");
    }
    if (job.c % 16u != 0u || job.t % 8u != 0u || job.c > 1024u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature transpose requires C % 16 == 0, T % 8 == 0 and C <= 1024");
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(job.c) * job.t * 2u;
    require_at(*job.input, 0, bytes, "feature transpose input");
    require_at(*job.output, 0, bytes, "feature transpose output");
    const std::uint64_t ibase = checked_base(*job.input, "feature transpose input");
    const std::uint64_t obase = checked_base(*job.output, "feature transpose output");
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    if (ibase + bytes > kLimit || obase + bytes > kLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature transpose buffers are outside the 32-bit window");
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 feature transpose has no device context");
    }

    // Large transposes: F2N into a contiguous [T][C] normal, then one
    // hardware perm [0,2,3,1] task per 8 output-channel group writes the
    // feature [T][C] plane layout directly, avoiding the generic native-B
    // pack and the C*C*T identity MatMul.
    if (job.c >= 256u && job.c % 8u == 0u && job.t % 8u == 0u) {
        const std::uint64_t normal_bytes =
            static_cast<std::uint64_t>(job.c) * job.t * 2u;
        Buffer normal = DeviceAccess::allocate(state->device, normal_bytes, 0);
        ProgramAccess::retain(program, normal);
        LayoutTransformJob f2n;
        f2n.feature = job.input;
        f2n.normal = &normal;
        f2n.c = job.c;
        f2n.t = job.t;
        f2n.normal_row_stride = job.c;
        f2n.direction = LayoutTransformDirection::FeatureToNormal;
        encode_layout_transform(program, f2n);
        const std::uint64_t nbase = checked_base(normal, "layout normal");
        const std::uint32_t w = job.c / 8u;
        const std::uint32_t groups = job.t / 8u;
        std::unique_ptr<ParallelScope> parallel;
        if (groups > 1u && ProgramAccess::can_begin_parallel(program)) {
            parallel = std::make_unique<ParallelScope>(program);
        }
        for (std::uint32_t g = 0; g < groups; ++g) {
            const std::uint64_t src =
                nbase + static_cast<std::uint64_t>(g) * 8u * job.c * 2u;
            const std::uint64_t dst =
                obase + static_cast<std::uint64_t>(g) * job.c * 16u;
            RawTask task = make_hw_channel_transpose_task(
                static_cast<std::uint32_t>(src),
                static_cast<std::uint32_t>(dst), w);
            ProgramAccess::append(program, std::move(task));
        }
        return;
    }

    // Fast path: feature [C][T] -> normal [T][C] -> native B [T][C] ->
    // identity MatMul -> feature [T][C].  The identity uses a native-A
    // feature, so C only needs to satisfy the native-A K%16 rule.
    const std::uint32_t cpad = align32(job.c);
    const std::uint32_t tpad = align32(job.t);
    // Pad the intermediate normal rows to a full 32-element K group so the
    // native B pack has only full 16x32 blocks (no per-row K-tail copies).
    // The zeroed allocation supplies the padding columns.
    const std::uint64_t normal_bytes =
        static_cast<std::uint64_t>(cpad) * job.t * 2u;
    Buffer normal_in = DeviceAccess::allocate(state->device, normal_bytes, 0);
    const std::uint64_t b_bytes =
        static_cast<std::uint64_t>(cpad) * tpad * 2u;
    Buffer native_b = DeviceAccess::allocate(state->device, b_bytes, 0);
    const std::uint64_t identity_bytes =
        static_cast<std::uint64_t>(cpad) * job.c * 2u;
    Buffer identity = DeviceAccess::allocate(state->device, identity_bytes, 0);
    ProgramAccess::retain(program, normal_in);
    ProgramAccess::retain(program, native_b);
    ProgramAccess::retain(program, identity);
    {
        const std::vector<std::uint16_t> diag = diagonal_feature(job.c);
        identity.write(diag.data(), diag.size() * sizeof(std::uint16_t));
    }

    LayoutTransformJob f2n;
    f2n.feature = job.input;
    f2n.normal = &normal_in;
    f2n.c = job.c;
    f2n.t = job.t;
    f2n.normal_row_stride = cpad;
    f2n.direction = LayoutTransformDirection::FeatureToNormal;
    encode_layout_transform(program, f2n);

    MatMulBPackJob pack;
    pack.transposed = &normal_in;
    pack.native_b = &native_b;
    pack.n = job.t;
    pack.k = cpad;
    // Device allocations are zeroed and only valid rows/K prefixes are
    // written, so padding remains zero across resubmits.
    pack.destination_zero_filled = true;
    encode_matmul_b_pack(program, pack);

    MatMulJob mm;
    mm.input = &identity;
    mm.weight = &native_b;
    mm.output = job.output;
    mm.m = job.c;
    mm.k = job.c;
    mm.n = job.t;
    mm.a_native = true;
    mm.a_storage_stride = job.c;
    encode_matmul(program, mm);
}

bool try_encode_feature_transpose_concat(
    Program& program, const FeatureTransposeConcatJob& job) {
    if (job.inputs == nullptr || job.output == nullptr || job.count < 2u ||
        job.c == 0 || job.t == 0) {
        return false;
    }
    const std::uint32_t stride = job.stride == 0 ? job.t : job.stride;
    // The combined path uses one native identity MatMul over all heads and
    // keeps each head's T channels followed by (stride-T) zero channels for
    // the PV 1x1 convolution's 32-aligned K.  Require shapes the F2N fast
    // path and the MatMul/B pack support.
    if (job.c % 16u != 0u || job.c > 1024u || job.t % 8u != 0u ||
        job.t > 1024u || stride < job.t || stride % 8u != 0u) {
        return false;
    }
    const std::uint64_t n64 =
        static_cast<std::uint64_t>(job.count) * stride;
    // The combined MatMul output uses N=count*stride channels and the native
    // B layout is 32-channel padded; require N to be a full 32-channel atom
    // so no channel tail is written past the output feature.
    if (n64 == 0 || n64 > 8192u || n64 > 0xffffffffu || n64 % 32u != 0u)
        return false;
    const std::uint32_t n = static_cast<std::uint32_t>(n64);
    const std::uint32_t cpad = align32(job.c);
    if (cpad > 8192u) return false;

    const std::uint64_t bytes =
        static_cast<std::uint64_t>(job.c) * job.t * 2u;
    require_at(*job.output, 0,
               static_cast<std::uint64_t>(n) * job.c * 2u,
               "feature transpose concat output");
    for (std::uint32_t h = 0; h < job.count; ++h) {
        if (job.inputs[h] == nullptr) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 feature transpose concat input is missing");
        }
        require_at(*job.inputs[h], 0, bytes,
                   "feature transpose concat input");
    }

    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 feature transpose concat has no device context");
    }
    // Combined normal rows are grouped by head with `stride` rows per head;
    // only the first T rows of each block are written by F2N, so the padding
    // rows stay zero.  The native B and identity A buffers are sized for one
    // MatMul over all head columns.
    const std::uint64_t normal_bytes =
        static_cast<std::uint64_t>(n) * cpad * 2u;
    Buffer normal = DeviceAccess::allocate(state->device, normal_bytes, 0);
    Buffer native_b = DeviceAccess::allocate(state->device, normal_bytes, 0);
    const std::uint64_t identity_bytes =
        static_cast<std::uint64_t>(cpad) * job.c * 2u;
    Buffer identity =
        DeviceAccess::allocate(state->device, identity_bytes, 0);
    ProgramAccess::retain(program, normal);
    ProgramAccess::retain(program, native_b);
    ProgramAccess::retain(program, identity);
    {
        const std::vector<std::uint16_t> diag = diagonal_feature(job.c);
        identity.write(diag.data(), diag.size() * sizeof(std::uint16_t));
    }

    // Merge the per-head F2N conversions into one parallel batch slice.
    program.begin_parallel_batch();
    for (std::uint32_t h = 0; h < job.count; ++h) {
        program.begin_batch_lane();
        Buffer view = DeviceAccess::view(
            normal, static_cast<std::uint64_t>(h) * stride * cpad * 2u,
            static_cast<std::uint64_t>(job.t) * cpad * 2u);
        LayoutTransformJob f2n;
        f2n.feature = job.inputs[h];
        f2n.normal = &view;
        f2n.c = job.c;
        f2n.t = job.t;
        f2n.normal_row_stride = cpad;
        f2n.direction = LayoutTransformDirection::FeatureToNormal;
        encode_layout_transform(program, f2n);
        program.end_batch_lane();
    }
    program.end_parallel_batch();

    MatMulBPackJob pack;
    pack.transposed = &normal;
    pack.native_b = &native_b;
    pack.n = n;
    pack.k = cpad;
    pack.destination_zero_filled = true;
    encode_matmul_b_pack(program, pack);

    MatMulJob mm;
    mm.input = &identity;
    mm.weight = &native_b;
    mm.output = job.output;
    mm.m = job.c;
    mm.k = job.c;
    mm.n = n;
    mm.a_native = true;
    mm.a_storage_stride = job.c;
    encode_matmul(program, mm);
    return true;
}

void encode_matmul_b_pack(Program& program, const MatMulBPackJob& job) {
    if (job.transposed == nullptr || job.native_b == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul B pack buffers are required");
    }
    const std::uint32_t n = job.n;
    const std::uint32_t k = job.k;
    if (n == 0 || k == 0 || n % 8u != 0 || k % 16u != 0 ||
        n > 8192u || k > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul B pack requires N % 8 == 0, K % 16 == 0 and dimensions <= 8192");
    }
    const std::uint32_t n_pad = align32(n);
    const std::uint32_t k_pad = align32(k);
    const std::uint64_t src_bytes =
        static_cast<std::uint64_t>(n) * k * 2u;
    const std::uint64_t dst_bytes =
        static_cast<std::uint64_t>(n_pad) * k_pad * 2u;
    const Buffer& source = *job.transposed;
    const Buffer& dest = *job.native_b;
    require_at(source, 0, src_bytes, "MatMul B pack source");
    require_at(dest, 0, dst_bytes, "MatMul B pack destination");
    const std::uint64_t sbase = checked_base(source, "MatMul B pack source");
    const std::uint64_t dbase = checked_base(dest, "MatMul B pack destination");
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    if (sbase + src_bytes > kLimit || dbase + dst_bytes > kLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul B pack buffers are outside the 32-bit window");
    }
    ProgramAccess::retain(program, source);
    ProgramAccess::retain(program, dest);

    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 MatMul B pack has no device context");
    }
    // One 1024-byte zero block for padded N rows / K tails.  A caller that
    // guarantees a zero-filled destination (such as feature_transpose's fresh
    // internal buffer) skips this allocation and the zero-fill tasks.
    Buffer zero;
    std::uint64_t zbase = 0;
    if (!job.destination_zero_filled) {
        zero = DeviceAccess::allocate(state->device, 1024u, 0);
        ProgramAccess::retain(program, zero);
        std::vector<std::uint16_t> zeros(512u, 0u);
        zero.write(zeros.data(), zeros.size() * 2u);
        zbase = checked_base(zero, "MatMul B pack zero");
    }

    const std::uint32_t kgroups = k_pad / 32u;
    const std::uint32_t ngroups = n_pad / 16u;
    const std::uint32_t src_row_pixels = k / 8u;

    // Padding blocks (padded N rows and partial K tails) need their full
    // 16x32 block zero before the valid-row copies.  A zero-filled
    // destination already satisfies that requirement and needs no zero pass.
    if (!job.destination_zero_filled) {
        for (std::uint32_t ng = 0; ng < ngroups; ++ng) {
            for (std::uint32_t kg = 0; kg < kgroups; ++kg) {
                const std::uint32_t n_start = ng * 16u;
                const std::uint32_t valid_rows =
                    n_start >= n ? 0u : std::min(16u, n - n_start);
                const std::uint32_t k_start = kg * 32u;
                const std::uint32_t kvalid =
                    k_start >= k ? 0u : std::min(32u, k - k_start);
                if (valid_rows != 16u || kvalid != 32u) {
                    const std::uint64_t dst_block =
                        dbase + (static_cast<std::uint64_t>(ng) * kgroups +
                                 kg) * 1024u;
                    append_contiguous_copy(
                        program, static_cast<std::uint32_t>(zbase),
                        static_cast<std::uint32_t>(dst_block), 512u);
                }
            }
        }
    }

    auto emit_data_tasks = [&]() {
        // With K == 32 there is exactly one 32-element K group, so the
        // native [N/32][1][16][32] layout is the plain [N][32] row-major
        // layout for all valid rows.  Copy the valid rows with one or two
        // large contiguous transfers instead of one task per 16 rows.
        if (kgroups == 1u && k == 32u) {
            constexpr std::uint32_t kRowsPerCopy = 8192u / 32u;
            for (std::uint32_t row = 0; row < n; row += kRowsPerCopy) {
                const std::uint32_t rows =
                    std::min(kRowsPerCopy, n - row);
                const std::uint64_t byte_offset =
                    static_cast<std::uint64_t>(row) * 32u * 2u;
                append_contiguous_copy(
                    program,
                    static_cast<std::uint32_t>(sbase + byte_offset),
                    static_cast<std::uint32_t>(dbase + byte_offset),
                    rows * 32u);
            }
            return;
        }
        // Full 16-row N groups for one 32-element K group are contiguous in
        // the normal source and separated by kgroups blocks in native B.
        // One DPU-only task writes all of them: the 8-channel output
        // surfaces step by kgroups*1024 bytes (SURFACE_ADD, size_e=0).
        const std::uint32_t full_groups = n / 16u;
        const std::uint32_t group_stride = kgroups * 1024u;
        if (full_groups != 0u) {
            const std::uint32_t line_notch = (src_row_pixels - 4u) << 19;
            for (std::uint32_t kg = 0; kg < kgroups; ++kg) {
                const std::uint32_t k_start = kg * 32u;
                const std::uint32_t kvalid =
                    k_start >= k ? 0u : std::min(32u, k - k_start);
                if (kvalid != 32u) continue;
                const std::uint64_t src_base =
                    sbase + static_cast<std::uint64_t>(k_start) * 2u;
                const std::uint64_t dst_base =
                    dbase + static_cast<std::uint64_t>(kg) * 1024u;
                RawTask task = make_transfer_task(
                    static_cast<std::uint32_t>(src_base),
                    static_cast<std::uint32_t>(dst_base),
                    4u, full_groups * 16u, 8u, line_notch, 0u,
                    4u, 16u, full_groups * 8u,
                    group_stride, 0u, group_stride);
                ProgramAccess::append(program, std::move(task));
            }
        }
        for (std::uint32_t ng = 0; ng < ngroups; ++ng) {
            for (std::uint32_t kg = 0; kg < kgroups; ++kg) {
                const std::uint64_t dst_block =
                    dbase + (static_cast<std::uint64_t>(ng) * kgroups + kg) * 1024u;
                const std::uint32_t n_start = ng * 16u;
                const std::uint32_t valid_rows =
                    n_start >= n ? 0u : std::min(16u, n - n_start);
                const std::uint32_t k_start = kg * 32u;
                const std::uint32_t kvalid =
                    k_start >= k ? 0u : std::min(32u, k - k_start);
                if (valid_rows == 0u || kvalid == 0u) continue;
                if (kvalid == 32u) {
                    if (ng < full_groups) continue;
                    const std::uint32_t line_notch =
                        (src_row_pixels - 4u) << 19;
                    const std::uint64_t src_base =
                        sbase +
                        (static_cast<std::uint64_t>(n_start) * k + k_start) * 2u;
                    RawTask task = make_transfer_task(
                        static_cast<std::uint32_t>(src_base),
                        static_cast<std::uint32_t>(dst_block),
                        4u, valid_rows, 8u, line_notch, 0u,
                        4u, valid_rows, 8u, 1024u, 0u, 1024u);
                    ProgramAccess::append(program, std::move(task));
                } else {
                    // Partial 16-element K tail: write each row's valid prefix
                    // contiguously.  The zero pass (or the caller's
                    // zero-filled destination) keeps the rest zero.
                    for (std::uint32_t row = 0; row < valid_rows; ++row) {
                        const std::uint64_t src_row =
                            sbase +
                            (static_cast<std::uint64_t>(n_start + row) * k +
                             k_start) * 2u;
                        append_contiguous_copy(
                            program, static_cast<std::uint32_t>(src_row),
                            static_cast<std::uint32_t>(dst_block + row * 64u),
                            kvalid);
                    }
                }
            }
        }
    };

    const std::uint64_t pack_elements =
        static_cast<std::uint64_t>(n) * k;
    // A zero-filled destination needs no zero-fill prefix, so there is no
    // extra serial-to-parallel barrier; packs from 20000 elements up (the
    // attention 64x400 B operand and the 400x64 feature transpose pack) can
    // use the parallel copy group.  Smaller 400x32 packs stay serial (and
    // use the contiguous shortcut above).
    const bool large_pack =
        pack_elements >= 65536u ||
        (job.destination_zero_filled && pack_elements >= 20000u);
    if (large_pack && ProgramAccess::can_begin_parallel(program)) {
        ParallelScope parallel(program);
        emit_data_tasks();
    } else {
        emit_data_tasks();
    }
}

}  // namespace rknpu::arch::rk3588
