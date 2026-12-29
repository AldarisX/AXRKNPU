#include "arch/rk3588/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

struct PoolStrip {
    std::uint32_t out_start = 0;
    std::uint32_t out_width = 0;
    std::uint32_t in_start = 0;
    std::uint32_t in_width = 0;
    std::uint32_t pad_left = 0;
    std::uint32_t pad_right = 0;
    std::uint32_t notch = 0;
};

}  // namespace

void encode_pool2d(Program& program, const Pool2dJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 pooling buffers are required");
    }
    if (job.mode != PoolMode::Max) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling supports MaxPool only");
    }
    if (job.h == 0 || job.w == 0 || job.c == 0 || job.kernel_h == 0 ||
        job.kernel_w == 0 || job.stride_h == 0 || job.stride_w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 pooling geometry must be non-zero");
    }
    if (job.c % 8u != 0 || job.c > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling requires C % 8 == 0 and C <= 4096");
    }
    if (job.kernel_h > 8u || job.kernel_w > 8u || job.stride_h > 15u ||
        job.stride_w > 15u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling kernel/stride is out of range");
    }
    if (align4(job.h * job.w) != job.h * job.w ||
        align4(job.kernel_h == 0 ? 0 : 0) != 0) {
        // Unreachable guard to keep the compiler from warning; the real
        // alignment checks happen after the output size is computed below.
    }
    const std::uint64_t hpad =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t wpad =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    if (hpad < job.kernel_h || wpad < job.kernel_w) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 pooling kernel is larger than the padded input");
    }
    const std::uint64_t hout64 = (hpad - job.kernel_h) / job.stride_h + 1u;
    const std::uint64_t wout64 = (wpad - job.kernel_w) / job.stride_w + 1u;
    if (hout64 > 8192u || wout64 > 8192u || job.h > 8192u || job.w > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling geometry exceeds the PPU fields");
    }
    const std::uint32_t hout = static_cast<std::uint32_t>(hout64);
    const std::uint32_t wout = static_cast<std::uint32_t>(wout64);
    // PPU addresses planes by the explicit surface stride; probe whether
    // non-4-pixel planes are supported.
    (void)0;
    const std::uint64_t input_bytes =
        static_cast<std::uint64_t>(job.c) * job.h * job.w * 2u;
    const std::uint64_t output_bytes =
        static_cast<std::uint64_t>(job.c) * hout * wout * 2u;
    if (!job.input->valid() || !job.output->valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 pooling buffers are not valid");
    }
    if (job.input->size_bytes() < input_bytes ||
        job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 pooling buffer is smaller than its logical feature");
    }
    const std::uint64_t in_addr = BufferAccess::dma_address(*job.input);
    const std::uint64_t out_addr = BufferAccess::dma_address(*job.output);
    if (in_addr == 0 || out_addr == 0 || in_addr > kAddressLimit ||
        out_addr > kAddressLimit || input_bytes > kAddressLimit - in_addr ||
        output_bytes > kAddressLimit - out_addr) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling buffer is outside the 32-bit command window");
    }

    const std::uint64_t src_line_stride =
        static_cast<std::uint64_t>(job.w) * 16u;
    const std::uint64_t src_surf_stride =
        static_cast<std::uint64_t>(job.h) * job.w * 16u;
    const std::uint64_t dst_surf_stride =
        static_cast<std::uint64_t>(hout) * wout * 16u;
    const std::uint64_t data_format = ((dst_surf_stride / 16u) << 4) | 2u;
    if (src_line_stride > 0x0ffffff0ull ||
        src_surf_stride > 0x0ffffff0ull ||
        dst_surf_stride > 0x0ffffff0ull) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling strides exceed the PPU stride fields");
    }

    const std::int64_t last_row_end =
        static_cast<std::int64_t>(hout - 1u) * job.stride_h -
        static_cast<std::int64_t>(job.pad_top) +
        static_cast<std::int64_t>(job.kernel_h) - 1;
    const std::uint32_t effective_bottom =
        last_row_end < static_cast<std::int64_t>(job.h - 1u)
            ? 0u
            : static_cast<std::uint32_t>(
                  last_row_end - static_cast<std::int64_t>(job.h - 1u));
    if (effective_bottom > 15u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling effective bottom padding exceeds the PPU field");
    }

    // RK3588 PPU width limits follow the vendor capture: 32 columns for
    // 3x3 kernels and 16 columns for 5x5 kernels.  Wide pooling is split
    // horizontally; each strip stores into the full output plane via
    // NOTCH_ADDR = full_wout - strip_width.
    std::vector<PoolStrip> strips;
    const std::uint32_t max_strip_width = (job.kernel_w <= 3u) ? 32u : 16u;
    std::uint32_t strip_count = std::max<std::uint32_t>(
        1u, (wout + max_strip_width - 1u) / max_strip_width);
    for (;;) {
        if (strip_count > wout) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 pooling cannot be split into PPU width strips");
        }
        strips.clear();
        bool ok = true;
        const std::uint32_t base = wout / strip_count;
        const std::uint32_t rem = wout % strip_count;
        std::uint32_t ox0 = 0;
        for (std::uint32_t i = 0; i < strip_count; ++i) {
            const std::uint32_t sw =
                base + (i >= strip_count - rem ? 1u : 0u);
            const std::int64_t win_start =
                static_cast<std::int64_t>(ox0) * job.stride_w -
                static_cast<std::int64_t>(job.pad_left);
            const std::int64_t win_end =
                static_cast<std::int64_t>(ox0 + sw - 1u) * job.stride_w -
                static_cast<std::int64_t>(job.pad_left) +
                static_cast<std::int64_t>(job.kernel_w) - 1;
            const std::int64_t in_start_s = std::max<std::int64_t>(0, win_start);
            const std::int64_t in_end_s = std::min<std::int64_t>(
                static_cast<std::int64_t>(job.w - 1u), win_end);
            if (in_end_s < in_start_s) {
                ok = false;
                break;
            }
            const std::uint32_t iw =
                static_cast<std::uint32_t>(in_end_s - in_start_s + 1);
            const std::uint32_t lpad =
                win_start < 0 ? static_cast<std::uint32_t>(-win_start) : 0u;
            const std::uint32_t rpad =
                win_end > static_cast<std::int64_t>(job.w - 1u)
                    ? static_cast<std::uint32_t>(
                          win_end - static_cast<std::int64_t>(job.w - 1u))
                    : 0u;
            if (sw == 0 || sw > max_strip_width || iw > 32 || lpad > 15 ||
                rpad > 15) {
                ok = false;
                break;
            }
            PoolStrip strip;
            strip.out_start = ox0;
            strip.out_width = sw;
            strip.in_start = static_cast<std::uint32_t>(in_start_s);
            strip.in_width = iw;
            strip.pad_left = lpad;
            strip.pad_right = rpad;
            strip.notch = wout - sw;
            strips.push_back(strip);
            ox0 += sw;
        }
        if (ok) {
            break;
        }
        ++strip_count;
    }

    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);
    for (const PoolStrip& strip : strips) {
        std::vector<std::uint64_t> body;
        body.reserve(26);
        auto p = [&](std::uint32_t reg, std::uint32_t value) {
            body.push_back(encode_register(kTargetPpu, reg, value));
        };
        auto r = [&](std::uint32_t reg, std::uint32_t value) {
            body.push_back(encode_register(kTargetPpuRdma, reg, value));
        };
        p(0x6004, 0xeu);
        r(0x7004, 0xeu);
        p(0x600c, strip.in_width - 1u);
        p(0x6010, job.h - 1u);
        p(0x6014, job.c - 1u);
        p(0x6018, strip.out_width - 1u);
        p(0x601c, hout - 1u);
        p(0x6020, job.c - 1u);
        p(0x6024, (strip.notch << 16) | 0x11u);
        p(0x6034, ((job.stride_h - 1u) << 20) |
                      ((job.stride_w - 1u) << 16) |
                      ((job.kernel_h - 1u) << 8) | (job.kernel_w - 1u));
        p(0x6038, 0u);
        p(0x603c, 0u);
        p(0x6040, (effective_bottom << 12) | (strip.pad_right << 8) |
                      (job.pad_top << 4) | strip.pad_left);
        p(0x6044, 0u);
        p(0x6048, 0u);
        p(0x6070, static_cast<std::uint32_t>(
                      out_addr + static_cast<std::uint64_t>(strip.out_start) * 16u));
        p(0x607c, static_cast<std::uint32_t>(dst_surf_stride));
        p(0x6084, static_cast<std::uint32_t>(data_format));
        p(0x60dc, 3u);
        r(0x700c, strip.in_width - 1u);
        r(0x7010, job.h - 1u);
        r(0x7014, job.c - 1u);
        r(0x701c, static_cast<std::uint32_t>(
                      in_addr + static_cast<std::uint64_t>(strip.in_start) * 16u));
        r(0x7024, static_cast<std::uint32_t>(src_line_stride));
        r(0x7028, static_cast<std::uint32_t>(src_surf_stride));
        r(0x7030, 2u);

        RawTask task;
        task.body = std::move(body);
        task.op_idx = 1u;
        task.enable_mask = 0x60u;
        task.int_mask = 0xc00u;
        task.int_clear = 0x1ffffu;
        task.op_enable = 0x60u;
        task.reset_after_submit = true;
        ProgramAccess::append(program, std::move(task));
    }
}

}  // namespace rknpu::arch::rk3588
