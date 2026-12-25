#include "arch/rk356x/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk356x {

using namespace rknpu::detail;

namespace {

using Word = std::uint64_t;

void reg(std::vector<Word>& body, std::uint64_t target, std::uint32_t offset,
         std::uint32_t value) {
    body.push_back(encode_register(target, offset, value));
}

std::uint64_t checked_bytes(std::uint64_t elements, std::uint64_t element_size,
                            const char* what) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / element_size ||
        elements * element_size > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, std::string(what) + " is too large");
    }
    return elements * element_size;
}

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}


}  // namespace

void encode_pool2d(Program& program, const Pool2dJob& job) {
    if (job.mode != PoolMode::Max) {
        throw Error(ErrorCode::Unsupported,
                    "only FP16 MaxPool is implemented for RK356x");
    }
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "pooling input and output buffers are required");
    }
    if (job.h == 0 || job.w == 0 || job.c == 0 || job.kernel_h == 0 ||
        job.kernel_w == 0 || job.stride_h == 0 || job.stride_w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "pooling geometry must be non-zero");
    }
    if (job.c < 4 || job.c % 4 != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MaxPool requires C % 4 == 0");
    }
    if (job.kernel_h > 8 || job.kernel_w > 8 || job.stride_h > 8 ||
        job.stride_w > 8) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MaxPool supports kernel and stride up to 8");
    }
    if (job.h > 8191 || job.w > 8191 || job.c > 8192 ||
        job.pad_top > 15 || job.pad_left > 15) {
        throw Error(ErrorCode::Unsupported,
                    "pooling exceeds the PPU input geometry fields");
    }
    const std::uint64_t hpad =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t wpad =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    if (hpad < job.kernel_h || wpad < job.kernel_w) {
        throw Error(ErrorCode::InvalidArgument,
                    "pooling kernel is larger than the padded input");
    }
    const std::uint32_t hout =
        static_cast<std::uint32_t>((hpad - job.kernel_h) / job.stride_h + 1);
    const std::uint32_t wout =
        static_cast<std::uint32_t>((wpad - job.kernel_w) / job.stride_w + 1);
    if (hout == 0 || wout == 0 || hout > 8192 || wout > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "pooling output exceeds the PPU output geometry fields");
    }

    const std::int64_t last_row_end =
        static_cast<std::int64_t>(hout - 1u) * job.stride_h -
        static_cast<std::int64_t>(job.pad_top) +
        static_cast<std::int64_t>(job.kernel_h) - 1;
    const std::uint32_t effective_bottom =
        last_row_end < static_cast<std::int64_t>(job.h - 1u)
        ? 0u
        : static_cast<std::uint32_t>(last_row_end -
                                     static_cast<std::int64_t>(job.h - 1u));
    if (effective_bottom > 15) {
        throw Error(ErrorCode::Unsupported,
                    "effective pooling bottom padding exceeds the PPU field");
    }

    const std::uint64_t input_plane_pixels = align4(
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(job.h) * job.w));
    const std::uint64_t output_plane_pixels = align4(
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(hout) * wout));
    const std::uint64_t input_bytes = checked_bytes(
        static_cast<std::uint64_t>(job.c / 4) * input_plane_pixels * 4, 2,
        "pooling input tensor");
    const std::uint64_t output_bytes = checked_bytes(
        static_cast<std::uint64_t>(job.c / 4) * output_plane_pixels * 4, 2,
        "pooling output tensor");
    if (job.input->size_bytes() < input_bytes ||
        job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 MaxPool buffer is smaller than the logical tensor");
    }

    const std::uint64_t src_line_stride = static_cast<std::uint64_t>(job.w) * 8;
    const std::uint64_t src_surf_stride = input_plane_pixels * 8;
    const std::uint64_t dst_surf_stride = output_plane_pixels * 8;
    const std::uint64_t data_format =
        ((dst_surf_stride / 16u) << 4) | 2u;
    if ((dst_surf_stride & 15u) != 0 ||
        src_line_stride > 0x0ffffff0ull ||
        src_surf_stride > 0x0ffffff0ull ||
        dst_surf_stride > 0x0ffffff0ull) {
        throw Error(ErrorCode::Unsupported,
                    "pooling strides exceed the PPU stride fields");
    }

    const std::uint64_t in_addr = BufferAccess::dma_address(*job.input);
    const std::uint64_t out_addr = BufferAccess::dma_address(*job.output);
    auto check_range = [](std::uint64_t base, std::uint64_t bytes,
                          const char* what) {
        if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
            bytes > (std::uint64_t{1} << 32) - base) {
            throw Error(ErrorCode::Unsupported,
                        std::string("FP16 MaxPool ") + what +
                            " is outside the 32-bit address window");
        }
    };
    check_range(in_addr, input_bytes, "input");
    check_range(out_addr, output_bytes, "output");
    if ((in_addr & 15u) != 0 || (out_addr & 15u) != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MaxPool buffers must be 16-byte aligned");
    }

    // RK3566 PPU limits observed from vendor captures and direct probes:
    // one PPU task can consume at most 32 input columns, and the output
    // strip is limited to 32 columns for 3x3 (16 for 5x5). Wide pooling
    // layers are split horizontally; each strip is stored into the full
    // output plane via NOTCH_ADDR = full_wout - strip_width.
    struct PoolStrip {
        std::uint32_t out_start = 0;
        std::uint32_t out_width = 0;
        std::uint32_t in_start = 0;
        std::uint32_t in_width = 0;
        std::uint32_t pad_left = 0;
        std::uint32_t pad_right = 0;
        std::uint32_t notch = 0;
    };
    std::vector<PoolStrip> strips;
    const std::uint32_t max_strip_width = (job.kernel_w <= 3u) ? 32u : 16u;
    std::uint32_t strip_count = std::max<std::uint32_t>(
        1u, (wout + max_strip_width - 1u) / max_strip_width);
    for (;;) {
        if (strip_count > wout) {
            throw Error(ErrorCode::Unsupported,
                        "pooling cannot be split into PPU width strips");
        }
        strips.clear();
        bool ok = true;
        const std::uint32_t base = wout / strip_count;
        const std::uint32_t rem = wout % strip_count;
        std::uint32_t ox0 = 0;
        for (std::uint32_t i = 0; i < strip_count; ++i) {
            // Match the vendor's balanced split: the last strips receive the
            // remainder (e.g. 33 -> 16 + 17, 200 -> 28x3 + 29x4).
            const std::uint32_t sw =
                base + (i >= strip_count - rem ? 1u : 0u);
            const std::int64_t win_start =
                static_cast<std::int64_t>(ox0) * job.stride_w -
                static_cast<std::int64_t>(job.pad_left);
            const std::int64_t win_end =
                static_cast<std::int64_t>(ox0 + sw - 1u) * job.stride_w -
                static_cast<std::int64_t>(job.pad_left) +
                static_cast<std::int64_t>(job.kernel_w) - 1;
            const std::int64_t in_start_s =
                std::max<std::int64_t>(0, win_start);
            const std::int64_t in_end_s = std::min<std::int64_t>(
                static_cast<std::int64_t>(job.w - 1u), win_end);
            if (in_end_s < in_start_s) {
                ok = false;
                break;
            }
            const std::uint32_t iw =
                static_cast<std::uint32_t>(in_end_s - in_start_s + 1);
            const std::uint32_t lpad =
                win_start < 0
                ? static_cast<std::uint32_t>(-win_start)
                : 0u;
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

    std::vector<RawTask> tasks;
    tasks.reserve(strips.size());
    for (const PoolStrip& strip : strips) {
        RawTask task;
        task.op_idx = 1;
        task.enable_mask = 0x60;
        task.int_mask = 0xc00;
        task.op_enable = 0x60;
        task.reset_after_submit = true;
        std::vector<Word>& body = task.body;
        body.reserve(29);

        reg(body, kTargetPpu, 0x6004, 0x0000000e);
        reg(body, kTargetPpuRdma, 0x7004, 0x0000000e);
        reg(body, kTargetPpu, 0x600c, strip.in_width - 1u);
        reg(body, kTargetPpu, 0x6010, job.h - 1u);
        reg(body, kTargetPpu, 0x6014, job.c - 1u);
        reg(body, kTargetPpu, 0x6018, strip.out_width - 1u);
        reg(body, kTargetPpu, 0x601c, hout - 1u);
        reg(body, kTargetPpu, 0x6020, job.c - 1u);
        reg(body, kTargetPpu, 0x6024,
            (strip.notch << 16) | 0x00000011u);
        reg(body, kTargetPpu, 0x6034,
            ((job.stride_h - 1u) << 20) | ((job.stride_w - 1u) << 16) |
                ((job.kernel_h - 1u) << 8) | (job.kernel_w - 1u));
        reg(body, kTargetPpu, 0x6038, 0);
        reg(body, kTargetPpu, 0x603c, 0);
        reg(body, kTargetPpu, 0x6040,
            (effective_bottom << 12) | (strip.pad_right << 8) |
                (job.pad_top << 4) | strip.pad_left);
        reg(body, kTargetPpu, 0x6044, 0x0000fbff);
        reg(body, kTargetPpu, 0x6048, 0x0000fbff);
        reg(body, kTargetPpu, 0x604c, 0x0000fbff);
        reg(body, kTargetPpu, 0x6050, 0x0000fbff);
        reg(body, kTargetPpu, 0x6070,
            static_cast<std::uint32_t>(out_addr +
                                       static_cast<std::uint64_t>(strip.out_start) * 8u));
        reg(body, kTargetPpu, 0x607c, static_cast<std::uint32_t>(dst_surf_stride));
        reg(body, kTargetPpu, 0x6084, static_cast<std::uint32_t>(data_format));
        reg(body, kTargetPpu, 0x60dc, 0x00000003);
        reg(body, kTargetPpuRdma, 0x700c, strip.in_width - 1u);
        reg(body, kTargetPpuRdma, 0x7010, job.h - 1u);
        reg(body, kTargetPpuRdma, 0x7014, job.c - 1u);
        reg(body, kTargetPpuRdma, 0x7018, 0x00000001);
        reg(body, kTargetPpuRdma, 0x701c,
            static_cast<std::uint32_t>(in_addr +
                                       static_cast<std::uint64_t>(strip.in_start) * 8u));
        reg(body, kTargetPpuRdma, 0x7024, static_cast<std::uint32_t>(src_line_stride));
        reg(body, kTargetPpuRdma, 0x7028, static_cast<std::uint32_t>(src_surf_stride));
        reg(body, kTargetPpuRdma, 0x7030, 0x00000002);
        tasks.push_back(std::move(task));
    }

    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);
    for (RawTask& task : tasks) {
        ProgramAccess::append(program, std::move(task));
    }
}

}  // namespace rknpu::arch::rk356x
