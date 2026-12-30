#include "arch/rk3588/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {
constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;
}

void encode_upsample(Program& program, const UpsampleJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 upsample buffers are required");
    }
    if (job.mode != UpsampleMode::Nearest || job.scale_h != 2u ||
        job.scale_w != 2u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample currently supports nearest 2x only");
    }
    if (job.h == 0 || job.w == 0 || job.c == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 upsample dimensions must be non-zero");
    }
    if (job.c % 8u != 0 || job.c > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample requires C % 8 == 0 and C <= 4096");
    }
    if ((job.h * job.w) % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample requires 4-pixel aligned input planes");
    }
    const std::uint32_t hout = 2u * job.h;
    const std::uint32_t wout = 2u * job.w;
    if (hout > 8192u || wout > 8192u || wout > 0x1fffu) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample geometry exceeds the DPU fields");
    }
    const std::uint64_t input_bytes =
        static_cast<std::uint64_t>(job.c) * job.h * job.w * 2u;
    const std::uint64_t output_bytes =
        static_cast<std::uint64_t>(job.c) * hout * wout * 2u;
    if (!job.input->valid() || !job.output->valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 upsample buffers are not valid");
    }
    if (job.input->size_bytes() < input_bytes ||
        job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 upsample buffer is smaller than its logical feature");
    }
    const std::uint64_t in_addr = BufferAccess::dma_address(*job.input);
    const std::uint64_t out_addr = BufferAccess::dma_address(*job.output);
    if (in_addr == 0 || out_addr == 0 || in_addr > kAddressLimit ||
        out_addr > kAddressLimit || input_bytes > kAddressLimit - in_addr ||
        output_bytes > kAddressLimit - out_addr) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample buffer is outside the 32-bit command window");
    }

    const std::uint32_t in_plane_bytes = job.h * job.w * 16u;
    const std::uint32_t out_plane_bytes = hout * wout * 16u;
    const std::uint32_t dst_line_stride = wout * 16u;
    const std::uint32_t notch = wout;
    const std::uint32_t groups = job.c / 8u;

    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);
    const bool can_parallel =
        groups > 1u &&
        ProgramAccess::state(program).active_parallel_group == 0u &&
        ProgramAccess::can_begin_parallel(program);
    std::unique_ptr<ParallelScope> parallel;
    if (can_parallel) {
        parallel = std::make_unique<ParallelScope>(program);
    }
    for (std::uint32_t group = 0; group < groups; ++group) {
        std::vector<std::uint64_t> body;
        body.reserve(69);
        auto d = [&](std::uint32_t reg, std::uint32_t value) {
            body.push_back(encode_register(kTargetDpu, reg, value));
        };
        auto r = [&](std::uint32_t reg, std::uint32_t value) {
            body.push_back(encode_register(kTargetDpuRdma, reg, value));
        };
        d(0x4004, 0xeu);
        r(0x5004, 0xeu);
        d(0x400c, 0x1e5u);
        d(0x4010, 0x44000002u);
        d(0x4014, 0u);
        d(0x4020, static_cast<std::uint32_t>(
                      out_addr + static_cast<std::uint64_t>(group) * out_plane_bytes));
        d(0x4024, dst_line_stride);
        d(0x4030, wout - 1u);
        d(0x4034, job.h - 1u);
        d(0x4038, notch | (notch << 16));
        d(0x403c, 0x00070007u);
        d(0x4040, 0x53u);
        d(0x4044, 0u);
        d(0x4048, 0u);
        d(0x404c, 0u);
        d(0x4050, 0x126u);
        d(0x4054, 0u);
        d(0x4058, 7u);
        d(0x405c, ((job.h - 1u) << 16) | (wout - 1u));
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
        d(0x40c0, out_plane_bytes);
        d(0x40c4, 0u);
        for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
            d(reg, 0u);
        }
        r(0x500c, job.w - 1u);
        r(0x5010, job.h - 1u);
        r(0x5014, 7u);
        r(0x5018, static_cast<std::uint32_t>(
                      in_addr + static_cast<std::uint64_t>(group) * in_plane_bytes));
        r(0x501c, 0u);
        r(0x5020, 0u);
        r(0x5028, 0u);
        r(0x502c, 0u);
        r(0x5034, 1u);
        r(0x5038, 0u);
        r(0x5040, 0u);
        r(0x5044, 0xf841u);
        r(0x5048, 0x1249u);
        r(0x504c, 0u);
        r(0x5064, 0u);
        r(0x5068, 0x01010101u);
        r(0x506c, 0u);

        RawTask task;
        task.body = std::move(body);
        task.op_idx = 1u;
        task.enable_mask = 0x18u;
        task.int_mask = 0x300u;
        task.int_clear = 0x1ffffu;
        task.op_enable = 0x18u;
        ProgramAccess::append(program, std::move(task));
    }
}

}  // namespace rknpu::arch::rk3588
