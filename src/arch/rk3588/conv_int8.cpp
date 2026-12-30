// RK3588 raw INT8 dense convolution (INT8 x INT8 -> INT32).
//
// The hardware writes a raw INT32 feature [C2=4]; bias, zero-point correction,
// per-channel weight scales and activation are applied by the caller.  The
// input feature has C2=16 byte atoms and input channels are padded to the
// 32-channel int8 weight group; output channels are likewise padded to 32.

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
constexpr std::uint32_t kCbufBanks = 12u;
constexpr std::uint32_t kCbufBankBytes = 32768u;
constexpr std::uint32_t kInt8Group = 32u;
constexpr std::uint32_t kMaxCnaWidth = 2047u;
constexpr std::uint32_t kMaxDpuField = 8191u;

std::uint32_t align_up(std::uint32_t value, std::uint32_t alignment) {
    return ((value + alignment - 1u) / alignment) * alignment;
}

std::uint32_t ceil_div(std::uint64_t value, std::uint32_t divisor) {
    return static_cast<std::uint32_t>((value + divisor - 1u) / divisor);
}

std::uint64_t checked_addr(const Buffer& buffer, const char* what) {
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidState,
                    std::string("RK3588 ") + what + " buffer is not valid");
    }
    const std::uint64_t address = BufferAccess::dma_address(buffer);
    if (address == 0 || address >= kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " buffer is outside the 32-bit command window");
    }
    return address;
}

void require_region(std::uint64_t address, std::uint64_t bytes,
                    const char* what) {
    if (bytes > kAddressLimit || address > kAddressLimit - bytes) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " exceeds the 32-bit command window");
    }
}

struct Band {
    std::uint32_t in_start = 0;
    std::uint32_t in_rows = 0;
    std::uint32_t out_start = 0;
    std::uint32_t out_rows = 0;
    std::uint32_t pad_top = 0;
    std::uint32_t pad_bottom = 0;
};

struct BandPlan {
    std::vector<Band> bands;
    std::uint32_t cap_rows = 0;
};

// Plan spatial bands so each task's input rows and the 32-kernel weight atom
// fit the RK3588 CBUF. The int8 feature needs one extra data bank of slack in
// front of the weights, matching the int8 raw-conv hardware requirement.
BandPlan plan_bands(const Int8Conv2dJob& job, std::uint32_t hout,
                    std::uint32_t weight_req, std::uint32_t c_pad) {
    // Keep one additional bank for the int8 C2=16 feature DMA over-read.
    if (weight_req + 1u >= kCbufBanks) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution weights and feature slack exceed the CBUF");
    }
    const std::uint32_t data_max = kCbufBanks - weight_req - 1u;
    const std::uint64_t row_bytes =
        static_cast<std::uint64_t>(job.w) * c_pad;
    BandPlan plan;
    plan.cap_rows = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(data_max) * kCbufBankBytes) / row_bytes);
    if (plan.cap_rows < 4u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution input row block is below four rows");
    }
    auto make_band = [&](std::uint32_t out_start, std::uint32_t out_end,
                         bool last) -> Band {
        const std::int64_t start_signed =
            static_cast<std::int64_t>(out_start) * job.stride -
            static_cast<std::int64_t>(job.pad_top);
        const std::uint32_t in_start =
            start_signed > 0 ? static_cast<std::uint32_t>(start_signed) : 0u;
        if (in_start >= job.h) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band start exceeds the input");
        }
        const std::uint32_t remaining = job.h - in_start;
        const std::uint32_t in_rows = std::min(remaining, plan.cap_rows);
        if (in_rows < 4u) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band has fewer than 4 input rows");
        }
        const bool is_last = last || out_end == hout;
        const std::uint32_t pad_top_band =
            in_start == 0 ? job.pad_top : 0u;
        const std::uint32_t pad_bottom_band =
            is_last ? job.pad_bottom : 0u;
        const std::uint64_t span =
            static_cast<std::uint64_t>(in_rows) + pad_top_band +
            pad_bottom_band;
        if (span < job.kernel) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution kernel is larger than a band");
        }
        const std::uint32_t possible_rows = static_cast<std::uint32_t>(
            (span - job.kernel) / job.stride + 1u);
        if (out_end <= out_start || possible_rows < out_end - out_start) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band cannot produce its output rows");
        }
        Band band;
        band.in_start = in_start;
        band.in_rows = in_rows;
        band.out_start = out_start;
        band.out_rows = out_end - out_start;
        band.pad_top = pad_top_band;
        band.pad_bottom = pad_bottom_band;
        return band;
    };

    std::uint32_t out_start = 0;
    while (out_start < hout) {
        // Compute this band's output count from its available input rows, then
        // split at that boundary so the next band starts with a fresh budget.
        const std::int64_t start_signed =
            static_cast<std::int64_t>(out_start) * job.stride -
            static_cast<std::int64_t>(job.pad_top);
        const std::uint32_t in_start =
            start_signed > 0 ? static_cast<std::uint32_t>(start_signed) : 0u;
        if (in_start >= job.h) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band start exceeds the input");
        }
        const std::uint32_t remaining = job.h - in_start;
        const std::uint32_t in_rows = std::min(remaining, plan.cap_rows);
        if (in_rows == 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band has no input rows");
        }
        const bool last = in_rows == remaining;
        const std::uint32_t pad_top_band =
            in_start == 0 ? job.pad_top : 0u;
        const std::uint32_t pad_bottom_band =
            last ? job.pad_bottom : 0u;
        const std::uint64_t span =
            static_cast<std::uint64_t>(in_rows) + pad_top_band +
            pad_bottom_band;
        if (span < job.kernel) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution kernel is larger than a band");
        }
        std::uint32_t out_rows = static_cast<std::uint32_t>(
            (span - job.kernel) / job.stride + 1u);
        if (out_rows == 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band produces no output rows");
        }
        if (out_start + out_rows > hout) {
            out_rows = hout - out_start;
        }
        Band band;
        band.in_start = in_start;
        band.in_rows = in_rows;
        band.out_start = out_start;
        band.out_rows = out_rows;
        band.pad_top = pad_top_band;
        band.pad_bottom = pad_bottom_band;
        plan.bands.push_back(band);
        out_start += out_rows;
    }

    // The int8 CNA needs at least four input rows per task. A greedy split can
    // leave a tiny final band; move output-row boundaries back one at a time
    // until the final band gets four input rows (or report that this shape
    // cannot be tiled safely, letting the caller keep it in FP16).
    while (plan.bands.size() >= 2 && plan.bands.back().in_rows < 4u) {
        const std::uint32_t new_start = plan.bands.back().out_start - 1u;
        plan.bands.pop_back();
        Band& prev = plan.bands.back();
        if (new_start <= prev.out_start) {
            const std::uint32_t merged_start = prev.out_start;
            plan.bands.pop_back();
            plan.bands.push_back(make_band(merged_start, hout, true));
        } else {
            prev.out_rows = new_start - prev.out_start;
            if (prev.out_rows == 0) {
                throw Error(ErrorCode::Unsupported,
                            "RK3588 INT8 convolution band rebalancing emptied a band");
            }
            plan.bands.push_back(make_band(new_start, hout, true));
        }
    }
    if (plan.bands.empty() || plan.bands.back().in_rows < 4u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution cannot produce a band with 4 input rows");
    }
    for (const Band& band : plan.bands) {
        if (band.in_rows < 4u || band.out_rows == 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band is below the minimum input height");
        }
    }
    return plan;
}

std::uint32_t grains_for(const Int8Conv2dJob& job, const BandPlan& plan,
                         const Band& band, std::uint32_t band_count,
                         std::uint32_t c_pad) {
    const std::uint32_t stride_adj =
        (job.stride > 1u && band.pad_top == 0) ? (job.stride - 1u) : 0u;
    const std::uint32_t entries = ceil_div(
        static_cast<std::uint64_t>(job.w) * c_pad, 64u);
    const std::uint32_t limit = std::max<std::uint32_t>(
        8u, (1024u + entries - 1u) / entries + 2u);
    const std::uint32_t base = std::min(band.in_rows, limit);
    std::uint32_t grains = base + job.kernel + band.pad_top;
    grains = grains > stride_adj ? grains - stride_adj : grains;
    if (grains == 0 || grains > 1023u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution feature grain count is out of range");
    }
    return grains;
}

void build_task(Program& program, const Int8Conv2dJob& job,
                const Band& band, std::uint32_t weight_banks,
                std::uint32_t data_banks, std::uint64_t input_addr,
                std::uint64_t weight_addr, std::uint64_t output_addr,
                std::uint32_t hout, std::uint32_t wout,
                std::uint32_t c_pad, std::uint32_t n_pad,
                std::uint32_t grains, std::uint32_t entries) {
    const std::uint32_t taps = job.kernel * job.kernel;
    const std::uint32_t weight_bytes_task = n_pad * c_pad * taps;
    const std::uint32_t cbuf = (weight_banks << 4) | data_banks;
    const std::uint32_t full_plane_stride = hout * wout * 16u;
    // Raw INT32 output uses SIZE_E=7 and eight atoms per pixel (8 * 16-byte
    // pixels = 32 bits * 4 channels). This mirrors the validated int8 raw
    // writer.
    const std::uint32_t kiss_bs_ow_cfg = 0x7feu;

    std::vector<std::uint64_t> body;
    body.reserve(108u);
    auto cna = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetCna, reg, value));
    };
    auto core = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetCore, reg, value));
    };
    auto dpu = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };

    cna(0x1040, cbuf);
    cna(0x1104, 0u);
    cna(0x1100, 0u);
    cna(0x100c, 0u);  // INT8 input and process precision, direct mode
    dpu(0x4004, 0x0eu);
    cna(0x100c, 0u);
    cna(0x1010, grains << 4);
    cna(0x1014, (job.stride << 3) | job.stride);
    cna(0x1020, (job.w << 16) | band.in_rows);
    cna(0x1024, (((c_pad - 1u) & 0x3fu) << 16) | c_pad);
    cna(0x1028, wout);
    cna(0x102c, wout * band.out_rows);
    cna(0x1030, weight_bytes_task);
    cna(0x1034, c_pad * taps);
    cna(0x1038, (job.kernel << 24) | (job.kernel << 16) | n_pad);
    cna(0x1040, cbuf);
    cna(0x1044, entries);
    cna(0x104c, 0xbu);
    cna(0x1050, 0x10000u);
    cna(0x1054, 0x10000u);
    cna(0x1058, 0x10000u);
    cna(0x105c, 0x10000u);
    cna(0x1060, 0u);
    cna(0x1064, 0u);
    cna(0x1068, (job.pad_left << 4) | band.pad_top);
    cna(0x1070, static_cast<std::uint32_t>(input_addr));
    cna(0x1074, 0u);
    cna(0x1078, 0x000f000fu);
    cna(0x107c, 4u * job.w);
    cna(0x1080, static_cast<std::uint32_t>(job.w * (job.h - 4u)));
    cna(0x1084, (job.w << 16) | band.in_rows);
    cna(0x1088, c_pad);
    cna(0x1100, 0u);
    cna(0x1104, 0u);
    cna(0x1110, static_cast<std::uint32_t>(weight_addr));
    for (std::uint32_t reg = 0x1140; reg <= 0x1184; reg += 4u) {
        cna(reg, 0u);
    }

    core(0x3010, 0u);
    core(0x3014, ((band.out_rows - 1u) << 16) | (wout - 1u));
    core(0x3018, n_pad - 1u);
    core(0x301c, 0u);
    core(0x3030, 0u);

    dpu(0x400c, 0x1e4u);
    dpu(0x4010, 0x80000000u);  // raw INT32 output, INT8 processing
    dpu(0x4014, 0u);
    dpu(0x4020, static_cast<std::uint32_t>(output_addr));
    dpu(0x4024, full_plane_stride);
    dpu(0x4030, wout - 1u);
    dpu(0x4034, band.out_rows - 1u);
    dpu(0x4038, 0u);
    dpu(0x403c, ((n_pad - 1u) << 16) | (n_pad - 1u));
    dpu(0x4040, 0x53u);  // no bias
    dpu(0x4044, 0u);
    dpu(0x4048, 0u);
    dpu(0x404c, 0u);
    dpu(0x4050, kiss_bs_ow_cfg);
    dpu(0x4054, 0u);
    dpu(0x4058, n_pad - 1u);
    dpu(0x405c, ((band.out_rows - 1u) << 16) | (wout - 1u));
    dpu(0x4060, 0x53u);
    dpu(0x4064, 0u);
    dpu(0x4068, 0u);
    dpu(0x406c, 0u);
    dpu(0x4070, 0x383u);
    dpu(0x4074, 0u);
    dpu(0x4078, 1u);
    dpu(0x407c, 0u);
    dpu(0x4080, 0u);
    dpu(0x4084, 1u);
    dpu(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        dpu(reg, 0u);
    }
    dpu(0x40c0, 8u * full_plane_stride);
    dpu(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        dpu(reg, 0u);
    }

    RawTask task;
    task.body = std::move(body);
    task.op_idx = 1u;
    task.enable_mask = 0x0du;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = task.enable_mask;
    ProgramAccess::append(program, std::move(task));
}

}  // namespace

void encode_conv2d_int8(Program& program, const Int8Conv2dJob& job) {
    if (job.input == nullptr || job.weight == nullptr ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 convolution buffers are required");
    }
    if (job.h == 0 || job.w == 0 || job.cin == 0 || job.cout == 0 ||
        job.kernel == 0 || job.stride == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 convolution geometry must be non-zero");
    }
    if (job.kernel != 3u || job.stride > 2u ||
        job.pad_top != 1u || job.pad_bottom != 1u ||
        job.pad_left != 1u || job.pad_right != 1u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution supports 3x3 stride 1/2 pad 1 only");
    }
    if (job.h < 4u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution requires H >= 4");
    }
    if (job.w > kMaxCnaWidth || job.h > kMaxDpuField) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution input extent exceeds the CNA/DPU fields");
    }
    if (job.cin > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution input channels exceed 4096");
    }
    const std::uint32_t c_pad = align_up(job.cin, kInt8Group);
    const std::uint32_t n_pad = align_up(job.cout, kInt8Group);
    const std::uint32_t taps = job.kernel * job.kernel;
    const std::uint64_t padded_h =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t padded_w =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    const std::uint64_t hout64 = (padded_h - job.kernel) / job.stride + 1u;
    const std::uint64_t wout64 = (padded_w - job.kernel) / job.stride + 1u;
    if (hout64 == 0 || wout64 == 0 || wout64 > kMaxDpuField ||
        hout64 > kMaxDpuField) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution output extent exceeds the cube fields");
    }
    const std::uint32_t hout = static_cast<std::uint32_t>(hout64);
    const std::uint32_t wout = static_cast<std::uint32_t>(wout64);
    if (wout > kMaxCnaWidth || hout > kMaxCnaWidth) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution output extent exceeds the CNA width field");
    }
    if (static_cast<std::uint64_t>(wout) * hout > 0x3ffffu) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution output atomics exceed the CNA field");
    }

    // The host pack helpers allocate for aligned C and N, and the hardware
    // writes all padded output channels.
    const std::uint64_t input_bytes =
        static_cast<std::uint64_t>(c_pad) * job.h * job.w;
    const std::uint64_t weight_bytes =
        static_cast<std::uint64_t>(n_pad) * c_pad * taps;
    const std::uint64_t output_bytes =
        static_cast<std::uint64_t>(n_pad) * hout * wout * 4u;
    if (!job.input->valid() || !job.weight->valid() ||
        !job.output->valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 INT8 convolution buffers are not valid");
    }
    if (job.input->size_bytes() < input_bytes ||
        job.weight->size_bytes() < weight_bytes ||
        job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 INT8 convolution buffer is smaller than its padded tensor");
    }
    if (input_bytes > kAddressLimit || weight_bytes > kAddressLimit ||
        output_bytes > kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution tensor is too large");
    }
    const std::uint64_t input_addr =
        checked_addr(*job.input, "INT8 convolution input");
    const std::uint64_t weight_addr =
        checked_addr(*job.weight, "INT8 convolution weight");
    const std::uint64_t output_addr =
        checked_addr(*job.output, "INT8 convolution output");
    require_region(input_addr, input_bytes, "INT8 convolution input");
    require_region(weight_addr, weight_bytes, "INT8 convolution weight");
    require_region(output_addr, output_bytes, "INT8 convolution output");

    const std::uint64_t weight_per_kernel =
        static_cast<std::uint64_t>(c_pad) * taps;
    const std::uint64_t weight_atom_bytes =
        static_cast<std::uint64_t>(kInt8Group) * weight_per_kernel;
    // Keep one bank of headroom in addition to the 32-kernel atom. The int8
    // weight stream needs this margin when the atom nearly fills its banks.
    const std::uint32_t weight_req = std::max<std::uint32_t>(
        3u, ceil_div(weight_atom_bytes, kCbufBankBytes)) + 1u;
    if (weight_req + 1u >= kCbufBanks) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution weight atom exceeds the CBUF budget");
    }
    const BandPlan plan = plan_bands(job, hout, weight_req, c_pad);

    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.weight);
    ProgramAccess::retain(program, *job.output);

    std::uint32_t max_in_rows = 0;
    for (const Band& band : plan.bands) {
        max_in_rows = std::max(max_in_rows, band.in_rows);
    }
    const std::uint64_t max_band_input_bytes =
        static_cast<std::uint64_t>(max_in_rows) * job.w * c_pad;
    std::uint32_t data_banks = ceil_div(max_band_input_bytes, kCbufBankBytes);
    data_banks = std::max<std::uint32_t>(1u, data_banks) + 1u;  // int8 slack
    if (data_banks > kCbufBanks - 1u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution band exceeds the CBUF budget");
    }
    const std::uint32_t weight_banks = kCbufBanks - data_banks;
    if (weight_banks < weight_req) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution weight banks cannot fit the band plan");
    }
    const std::uint32_t entries =
        ceil_div(static_cast<std::uint64_t>(job.w) * c_pad, 64u);
    if (entries == 0 || entries > 0x3fffu) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 INT8 convolution data entries exceed the field");
    }
    const std::uint32_t band_count =
        static_cast<std::uint32_t>(plan.bands.size());
    for (const Band& band : plan.bands) {
        const std::uint64_t band_in_ptr =
            input_addr + static_cast<std::uint64_t>(band.in_start) *
                             job.w * 16u;
        const std::uint64_t band_out_base =
            output_addr + static_cast<std::uint64_t>(band.out_start) *
                              wout * 16u;
        if (band_in_ptr + static_cast<std::uint64_t>(band.in_rows) *
                              job.w * 16u > kAddressLimit ||
            band_out_base + static_cast<std::uint64_t>(band.out_rows) *
                                wout * 16u > kAddressLimit) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 INT8 convolution band pointer is outside the 32-bit window");
        }
        const std::uint32_t grains =
            grains_for(job, plan, band, band_count, c_pad);
        build_task(program, job, band, weight_banks, data_banks,
                   band_in_ptr, weight_addr, band_out_base, hout, wout,
                   c_pad, n_pad, grains, entries);
    }
}

}  // namespace rknpu::arch::rk3588
