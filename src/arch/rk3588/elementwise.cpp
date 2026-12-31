#include "arch/rk3588/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

// RK3588 DPU + DPU_RDMA elementwise cube limits.  The feature layout
// [C/8][H][W][8] is folded to a [C][H*W][1] cube, so the pixel count must fit
// the 13-bit cube width field (encoded as width-1).  The channel field is
// 13-bit as well; the vendor working set caps it at 4096.
constexpr std::uint32_t kMaxSpatial = 8192u;
constexpr std::uint32_t kMaxChannels = 4096u;

std::uint32_t ew_cfg_for(ElementwiseOp op, bool multi_pixel, bool broadcast) {
    // EW_CFG[19:16] is the EW ALU operation (2 Add, 3 Div, 4 Minus, 0 Max).
    // FP16 offline ALU operations need operand conversion active (bit 8
    // clear); Mul uses the EW multiplier path (bit 2 set, OP_CVT bypass).
    // The multi-pixel bit is cleared for per-channel ERDMA broadcast, where
    // one vector value is replicated over the whole spatial plane.
    const std::uint32_t width_bit =
        (multi_pixel && !broadcast) ? 0x10000000u : 0u;
    switch (op) {
        case ElementwiseOp::Add:
            return width_bit | 0x8202c0u;
        case ElementwiseOp::Sub:
            return width_bit | 0x8402c0u;
        case ElementwiseOp::Max:
            return width_bit | 0x8002c0u;
        case ElementwiseOp::Mul:
            return width_bit | 0x8003c4u;
        case ElementwiseOp::Div:
            // Verified against the vendor RK3588 Div task: EW ALU code 3
            // with data format 0x48000002 and RDMA feature 0x17841.
            return width_bit | 0x8303c0u;
    }
    throw Error(ErrorCode::InvalidArgument,
                "unknown RK3588 elementwise operation");
}

}  // namespace

void encode_elementwise(Program& program, const ElementwiseJob& job) {
    if (job.input_a == nullptr || job.input_b == nullptr ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 elementwise buffers are required");
    }
    if (job.broadcast_b && job.op == ElementwiseOp::Sub) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 per-channel broadcast subtraction is not implemented");
    }
    if (job.h == 0 || job.w == 0 || job.c == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 elementwise dimensions must be non-zero");
    }
    if (job.c % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 elementwise requires C % 8 == 0");
    }
    if (job.h > kMaxSpatial || job.w > kMaxSpatial) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 elementwise W/H exceeds the 13-bit cube fields");
    }
    const std::uint32_t width = job.h * job.w;
    if (job.c > kMaxChannels) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 elementwise channel count exceeds 4096");
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(job.c) * width * 2u;
    // A broadcast B operand is a compact per-channel FP16 vector [C].
    const std::uint64_t b_bytes =
        job.broadcast_b ? static_cast<std::uint64_t>(job.c) * 2u : bytes;
    const std::uint32_t band_plane = width * 16u;
    const std::uint32_t full_plane =
        job.plane_stride_bytes != 0u ? job.plane_stride_bytes : band_plane;
    if (job.plane_stride_bytes != 0u &&
        (job.plane_stride_bytes < band_plane ||
         (job.plane_stride_bytes % 16u) != 0u)) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 elementwise plane stride is out of range");
    }
    const std::uint32_t plane_gap = full_plane - band_plane;
    const std::uint64_t required_span =
        job.plane_stride_bytes != 0u
            ? (static_cast<std::uint64_t>(job.c) / 8u - 1u) * full_plane +
                  static_cast<std::uint64_t>(width) * 16u
            : bytes;
    if (!job.input_a->valid() || !job.input_b->valid() ||
        !job.output->valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 elementwise buffers are not valid");
    }
    if (job.input_a->size_bytes() < required_span ||
        job.input_b->size_bytes() <
            (job.broadcast_b ? b_bytes : required_span) ||
        job.output->size_bytes() < required_span) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 elementwise buffer is smaller than its logical feature");
    }
    const std::uint64_t a_addr = BufferAccess::dma_address(*job.input_a);
    const std::uint64_t b_addr = BufferAccess::dma_address(*job.input_b);
    const std::uint64_t c_addr = BufferAccess::dma_address(*job.output);
    constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;
    if (a_addr == 0 || b_addr == 0 || c_addr == 0 ||
        a_addr + bytes > kAddressLimit || b_addr + b_bytes > kAddressLimit ||
        c_addr + bytes > kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 elementwise buffer is outside the 32-bit command window");
    }

    // Large elementwise operations are independent across channel groups.
    // Split them into up to three C2=8-aligned bands and run them in one
    // parallel group unless the caller already placed this task inside a
    // parallel group (for example Softmax's own channel-band stages).
    const bool can_split =
        job.plane_stride_bytes == 0u &&
        ProgramAccess::state(program).active_parallel_group == 0u &&
        ProgramAccess::can_begin_parallel(program) &&
        job.c >= 16u && job.c % 8u == 0u &&
        static_cast<std::uint64_t>(job.c) * width >=
            (job.c == 32u ? 200u : (job.c == 16u || job.c > 32u ? 400u : 500u)) *
                1024u;
    if (can_split) {
        const std::uint32_t units = job.c / 8u;
        const std::uint32_t count = std::min<std::uint32_t>(3u, units);
        if (count >= 2u) {
            const std::uint64_t feature_plane_bytes =
                static_cast<std::uint64_t>(width) * 16u;
            ParallelScope parallel(program);
            std::uint32_t c0 = 0;
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint32_t u =
                    units / count + (i < units % count ? 1u : 0u);
                const std::uint32_t ct = u * 8u;
                const std::uint64_t feature_offset =
                    static_cast<std::uint64_t>(c0 / 8u) *
                    feature_plane_bytes;
                const std::uint64_t feature_bytes =
                    static_cast<std::uint64_t>(ct) * width * 2u;
                Buffer input_a =
                    DeviceAccess::view(*job.input_a, feature_offset,
                                       feature_bytes);
                Buffer input_b =
                    job.broadcast_b
                        ? DeviceAccess::view(*job.input_b,
                                             static_cast<std::uint64_t>(c0) * 2u,
                                             static_cast<std::uint64_t>(ct) * 2u)
                        : DeviceAccess::view(*job.input_b, feature_offset,
                                             feature_bytes);
                Buffer output =
                    DeviceAccess::view(*job.output, feature_offset,
                                       feature_bytes);
                ElementwiseJob band_job = job;
                band_job.input_a = &input_a;
                band_job.input_b = &input_b;
                band_job.output = &output;
                band_job.c = ct;
                encode_elementwise(program, band_job);
                c0 += ct;
            }
            return;
        }
    }

    const std::uint32_t ew_cfg =
        ew_cfg_for(job.op, width > 1u, job.broadcast_b);
    const bool is_div = job.op == ElementwiseOp::Div;
    // Band geometry inside a wider feature: the output plane advance is the
    // full-plane size, and both RDMA operands skip the gap between the band's
    // rows and the next plane with their notch fields.  The DPU surface stride
    // (0x40c0) must also be the full-plane size; leaving it at the band size
    // writes every later channel plane at the wrong address.
    const std::uint32_t plane_stride = band_plane;
    const std::uint32_t dpu_output_stride = band_plane;
    const std::uint32_t dpu_surface_stride = full_plane;
    const std::uint32_t dpu_notch = 0u;
    const std::uint32_t mrdma_notch = plane_gap;
    const std::uint32_t erdma_notch = plane_gap;
    const std::uint32_t channels = job.c;

    std::vector<std::uint64_t> body;
    body.reserve(64);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };

    // DPU offline elementwise cube.  Geometry: W = H*W (pixels),
    // H = 1, C = logical channels; the C2=8 feature planes are contiguous.
    d(0x4004, 14u);
    r(0x5004, 14u);
    d(0x400c, 0x1e5u);   // offline, feature output to memory
    d(0x4010, 0x48000002u);  // FP16 in/proc/out
    d(0x4014, 0u);
    d(0x4020, static_cast<std::uint32_t>(c_addr));
    d(0x4024, dpu_output_stride);
    d(0x4030, job.w - 1u);
    d(0x4034, job.h - 1u);
    d(0x4038, dpu_notch);
    d(0x403c, ((channels - 1u) << 16) | (channels - 1u));
    d(0x4040, 0x53u);    // BS bypass
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 2u);
    d(0x4054, 0u);
    d(0x4058, channels - 1u);
    d(0x405c, ((job.h - 1u) << 16) | (job.w - 1u));
    d(0x4060, 0x53u);    // BN bypass
    d(0x4064, 0u);
    d(0x4068, 0u);
    d(0x406c, 0u);
    d(0x4070, ew_cfg);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, is_div ? 1u : 0x10001u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, dpu_surface_stride);
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }

    // MRDMA reads operand A, ERDMA reads operand B per pixel.
    r(0x500c, job.w - 1u);
    r(0x5010, job.h - 1u);
    r(0x5014, channels - 1u);
    r(0x5018, static_cast<std::uint32_t>(a_addr));
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    // ERDMA mode 0 reads one per-channel vector and broadcasts it over the
    // spatial plane; mode 1 (per-pixel) is used for same-shape operands.
    r(0x5034, (job.broadcast_b || width == 1u)
                  ? 8u
                  : 0x40000008u);
    r(0x5040, job.broadcast_b ? 16u : plane_stride);
    r(0x5038, static_cast<std::uint32_t>(b_addr));
    r(0x5044, is_div ? 0x17841u : 0x17849u);
    r(0x5048, 0u);
    r(0x504c, mrdma_notch);
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, erdma_notch);

    ProgramAccess::retain(program, *job.input_a);
    ProgramAccess::retain(program, *job.input_b);
    ProgramAccess::retain(program, *job.output);

    RawTask task;
    task.body = std::move(body);
    task.op_idx = 2u;
    task.enable_mask = 0x18u;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = 0x18u;
    ProgramAccess::append(program, std::move(task));
}

}  // namespace rknpu::arch::rk3588
