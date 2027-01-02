#include "arch/rk3588/encoders.hpp"

#include "arch/fp16.hpp"
#include "arch/rk3588/activation_tables.hpp"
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
constexpr std::uint32_t kMaxCubeField = 8191u;  // encoded as dimension - 1

std::uint32_t align8(std::uint32_t value) {
    return (value + 7u) & ~7u;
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
    std::uint32_t cap_pixels = 0;  // c3 only
};

BandPlan plan_bands(const Conv2dJob& job, std::uint32_t hout,
                    std::uint32_t weight_req, bool compact_c3,
                    bool depthwise, std::uint32_t effective_c,
                    std::uint32_t cap_rows_limit = 0u) {
    // Dense tasks stream weights per 16-channel output atom; the CBUF must
    // hold at least that atom's full C*K*K weight block.  Depthwise atoms
    // are 32 channels and fit in one bank for supported kernels.
    const std::uint32_t data_max = kCbufBanks - weight_req;
    if (data_max < 1) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution weights occupy the whole CBUF");
    }
    BandPlan plan;
    if (compact_c3) {
        plan.cap_pixels = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(data_max) * kCbufBankBytes) / 32u);
        const std::uint32_t walign = align8(job.w);
        plan.cap_rows = plan.cap_pixels / walign;
    } else {
        const std::uint64_t row_bytes =
            static_cast<std::uint64_t>(job.w) * effective_c * 2u;
        plan.cap_rows = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(data_max) * kCbufBankBytes) /
            row_bytes);
    }
    if (cap_rows_limit != 0u && plan.cap_rows > cap_rows_limit) {
        plan.cap_rows = cap_rows_limit;
    }
    if (plan.cap_rows == 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution input row does not fit a CBUF bank");
    }
    std::uint32_t out_start = 0;
    while (out_start < hout) {
        const std::int64_t start_signed =
            static_cast<std::int64_t>(out_start) * job.stride -
            static_cast<std::int64_t>(job.pad_top);
        const std::uint32_t in_start =
            start_signed > 0 ? static_cast<std::uint32_t>(start_signed) : 0u;
        if (in_start >= job.h) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution band start exceeds the input");
        }
        const std::uint32_t remaining = job.h - in_start;
        const std::uint32_t in_rows = std::min(remaining, plan.cap_rows);
        if (in_rows == 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution band has no input rows");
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
                        "RK3588 convolution kernel is larger than a band");
        }
        std::uint32_t out_rows = static_cast<std::uint32_t>(
            (span - job.kernel) / job.stride + 1u);
        if (out_rows == 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution band produces no output rows");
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
    return plan;
}

std::uint32_t grains_for(const Conv2dJob& job, const BandPlan& plan,
                         const Band& band, bool compact_c3,
                         std::uint32_t band_count, std::uint32_t c_task) {
    const std::uint32_t stride_adj =
        (job.stride > 1u && band.pad_top == 0) ? (job.stride - 1u) : 0u;
    std::uint32_t grains = 0;
    if (compact_c3) {
        const std::uint64_t raw =
            static_cast<std::uint64_t>(band.in_rows) + job.kernel +
            band.pad_top;
        if (band_count == 1) {
            grains = static_cast<std::uint32_t>(raw);
        } else {
            std::uint64_t value = std::min<std::uint64_t>(
                raw, std::min<std::uint64_t>(plan.cap_rows,
                                             job.h - band.in_start));
            grains = static_cast<std::uint32_t>(value);
        }
        grains = grains > stride_adj ? grains - stride_adj : grains;
    } else {
        // Depthwise tasks use a 32-channel atomic even for a smaller tail
        // tile, so its grain accounting is based on the 32-channel row size.
        const std::uint32_t c_for_grain =
            job.depthwise ? std::min(c_task, 32u) : c_task;
        const std::uint32_t entries =
            ceil_div(static_cast<std::uint64_t>(job.w) * c_for_grain, 32u);
        // Conservative grain limit: never below the vendor values observed
        // in captures for dense or depthwise shapes.
        const std::uint32_t limit = std::max<std::uint32_t>(
            8u, (1024u + entries - 1u) / entries + 2u);
        const std::uint32_t base = std::min(band.in_rows, limit);
        grains = base + job.kernel + band.pad_top;
        grains = grains > stride_adj ? grains - stride_adj : grains;
    }
    if (grains == 0 || grains > 1023u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution feature grain count is out of range");
    }
    return grains;
}

void append_full_register(std::vector<std::uint64_t>& body,
                          std::uint64_t target, std::uint32_t reg,
                          std::uint32_t value) {
    body.push_back(encode_register(target, reg, value));
}

void build_conv_task(Program& program, const Conv2dJob& job,
                     const Band& band, std::uint32_t weight_banks,
                     std::uint32_t data_banks, std::uint64_t input_addr,
                     std::uint64_t weight_addr, std::uint64_t output_addr,
                     std::uint64_t bias_addr, bool has_bias, bool silu,
                     bool depthwise, bool compact_c3, std::uint32_t hout,
                     std::uint32_t wout, std::uint32_t grains,
                     std::uint32_t entries, std::uint32_t cin_task,
                     std::uint32_t cout_task, bool load_lut) {
    const std::uint32_t taps = job.kernel * job.kernel;
    const std::uint32_t cin_pad = compact_c3 ? 8u : cin_task;
    const std::uint32_t cin_logical = compact_c3 ? 3u : cin_task;
    const std::uint32_t weight_bytes_task =
        compact_c3
            ? job.cout * 8u * taps * 2u
            : (depthwise ? cout_task * taps * 2u
                         : cout_task * job.cin * taps * 2u);
    const std::uint32_t cbuf = (weight_banks << 4) | data_banks;
    const std::uint32_t mode =
        depthwise ? 0x123u : (compact_c3 ? 0x6000a120u : 0x120u);
    const std::uint32_t dma_con1 = compact_c3 ? job.w : 4u * job.w;
    const std::uint32_t dma_con2 =
        compact_c3 ? job.w * (job.h - 1u) : job.w * (job.h - 4u);
    const bool direct_silu = silu && job.silu_direct_offset;
    const bool direct_wide = direct_silu && job.silu_direct_wide;
    const bool direct_mid = direct_silu && job.silu_direct_mid;
    const bool direct_q6 = direct_silu && job.silu_direct_q6;
    if (direct_silu && job.residual != nullptr) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 direct-offset SiLU does not support residual Add");
    }
    const bool legacy_silu = silu && !direct_silu;
    const std::uint32_t full_plane_stride = hout * wout * 16u;
    const std::uint32_t surfaces =
        (depthwise ? 4u : 2u) * (legacy_silu ? 2u : 1u);
    const std::uint32_t surface_add = surfaces * full_plane_stride;
    const std::uint32_t dpdu_cfg =
        legacy_silu ? (depthwise ? 0x7feu : 0x36eu)
                    : (depthwise ? 0x36eu : 0x126u);
    // Dense conv atomic width is 16 channels; depthwise uses 32-channel
    // atoms (its task fields align the output tile up to 32).
    const std::uint32_t atom = depthwise ? 32u : 16u;
    const std::uint32_t aligned_n =
        ((cout_task + atom - 1u) / atom) * atom;

    std::vector<std::uint64_t> body;
    if (load_lut) {
        // Fold the SiLU LUT loader into the first convolution task of each
        // core instead of emitting a separate DPU loader task.  The LUT
        // access writes precede the convolution's DPU wake word, so the
        // table is in place before the EW/LUT stage reads it.
        const auto& lut = direct_silu
            ? (direct_q6 ? kSiluDirectQ6Lut
                         : (direct_mid ? kSiluDirectMidLut
                                       : (direct_wide ? kSiluDirectWideLut
                                                      : kSiluDirectLut)))
            : kSiluLut;
        for (std::uint32_t table = 0; table < 2u; ++table) {
            body.push_back(encode_register(kTargetDpu, 0x4100,
                                           (2u | table) << 16));
            if (table == 0u && direct_silu) {
                body.push_back(encode_register(kTargetDpu, 0x4104,
                                               lut[0][0]));
            } else if (direct_silu) {
                for (std::uint32_t i = 0; i < 257u; ++i) {
                    body.push_back(encode_register(kTargetDpu, 0x4104,
                                                   lut[1][i * 2u]));
                }
                // Also populate the last physical entry for the overflow base.
                body.push_back(encode_register(kTargetDpu, 0x4100,
                                               (2u | 1u) << 16 | 512u));
                body.push_back(encode_register(kTargetDpu, 0x4104,
                                               lut[1][512]));
            } else {
                for (std::uint32_t i = 0; i < 513u; ++i) {
                    body.push_back(encode_register(kTargetDpu, 0x4104,
                                                   lut[table][i]));
                }
            }
        }
    }
    body.reserve(body.size() + (has_bias ? 126u : 108u));
    auto cna = [&](std::uint32_t reg, std::uint32_t value) {
        append_full_register(body, kTargetCna, reg, value);
    };
    auto core = [&](std::uint32_t reg, std::uint32_t value) {
        append_full_register(body, kTargetCore, reg, value);
    };
    auto dpu = [&](std::uint32_t reg, std::uint32_t value) {
        append_full_register(body, kTargetDpu, reg, value);
    };
    auto rdma = [&](std::uint32_t reg, std::uint32_t value) {
        append_full_register(body, kTargetDpuRdma, reg, value);
    };

    cna(0x1040, cbuf);
    cna(0x1104, 0u);
    cna(0x1100, 0u);
    cna(0x100c, mode);
    dpu(0x4004, silu ? 0x30u : 0xeu);
    if (has_bias) rdma(0x5004, silu ? 0x30u : 0xeu);
    cna(0x100c, mode);
    cna(0x1010, grains << 4);
    cna(0x1014, (job.stride << 3) | job.stride);
    cna(0x1020, (job.w << 16) | band.in_rows);
    cna(0x1024, (((cin_logical - 1u) & 0x3fu) << 16) | cin_pad);
    cna(0x1028, wout);
    cna(0x102c, wout * band.out_rows);
    cna(0x1030, weight_bytes_task);
    cna(0x1034, cin_pad * taps * 2u);
    cna(0x1038, (job.kernel << 24) | (job.kernel << 16) |
                    (depthwise ? 1u : cout_task));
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
    cna(0x107c, dma_con1);
    cna(0x1080, dma_con2);
    cna(0x1084, (job.w << 16) | band.in_rows);
    cna(0x1088, cin_pad);
    cna(0x1100, 0u);
    cna(0x1104, 0u);
    cna(0x1110, static_cast<std::uint32_t>(weight_addr));
    for (std::uint32_t reg = 0x1140; reg <= 0x1184; reg += 4u) {
        cna(reg, 0u);
    }
    if (job.input_offset != 0.0f) {
        const std::uint16_t pad_bits =
            arch::f32_to_f16(job.input_offset);
        if (arch::f16_to_f32(pad_bits) != job.input_offset) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution input offset is not FP16-exact");
        }
        cna(0x1184, (static_cast<std::uint32_t>(pad_bits) << 16) | pad_bits);
    }
    core(0x3010, depthwise ? 0x202u : 0x200u);
    core(0x3014, ((band.out_rows - 1u) << 16) | (wout - 1u));
    core(0x3018, aligned_n - 1u);
    core(0x301c, 0u);
    core(0x3030, 0u);

    dpu(0x400c, depthwise ? 0x1fcu : 0x1e4u);
    dpu(0x4010, legacy_silu ? 0xa8000002u
                             : (direct_silu && !depthwise ? 0x48000005u
                                                          : 0x48000002u));
    dpu(0x4014, 0u);
    dpu(0x4020, static_cast<std::uint32_t>(output_addr));
    dpu(0x4024, full_plane_stride);
    dpu(0x4030, wout - 1u);
    dpu(0x4034, band.out_rows - 1u);
    dpu(0x4038, 0u);
    dpu(0x403c, ((cout_task - 1u) << 16) | (aligned_n - 1u));
    dpu(0x4040, has_bias ? 0x20150u : 0x53u);
    dpu(0x4044, 0u);
    dpu(0x4048, 0u);
    dpu(0x404c, 0u);
    dpu(0x4050, dpdu_cfg);
    dpu(0x4054, 0u);
    dpu(0x4058, aligned_n - 1u);
    dpu(0x405c, ((band.out_rows - 1u) << 16) | (wout - 1u));
    dpu(0x4060, silu ? 0x20040u : 0x53u);
    // Direct offset SiLU: index = (x + 100) * 1024 - 92 * 1024.
    dpu(0x4064, legacy_silu ? 0x80000000u
                             : (direct_silu ? 0xc7b80000u : 0u));
    dpu(0x4068, legacy_silu ? 0x69840000u
                             : (direct_silu ? 0x64000000u : 0u));
    dpu(0x406c, 0u);
    dpu(0x4070, silu ? 0x302u : 0x383u);
    dpu(0x4074, 0u);
    dpu(0x4078, 1u);
    dpu(0x407c, 0u);
    dpu(0x4080, 0u);
    dpu(0x4084, 0x10001u);
    dpu(0x4088, direct_silu ? (direct_q6 ? 0x80006000u
                                         : (direct_mid ? 0x80009000u
                                                       : (direct_wide ? 0x80008000u
                                                                      : 0x8000a000u)))
                             : 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        dpu(reg, 0u);
    }
    dpu(0x40c0, surface_add);
    dpu(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        std::uint32_t value = 0u;
        if (silu) {
            if (reg == 0x4108) value = 0x68u;
            else if (reg == 0x410c)
                value = direct_silu ? 0x60600u : 0x50500u;
            else if (reg == 0x4110) value = direct_silu ? 0u : 0xffffc000u;
            else if (reg == 0x411c) value = 0x4000u;
            else if (reg == 0x4128) {
                value = direct_silu ? 0x00010000u : 0x40320000u;
            } else if (reg == 0x412c) {
                value = direct_silu ? (direct_q6 ? 0x80u
                                                 : (direct_mid ? 0x20u
                                                               : (direct_wide ? 0x40u : 0u)))
                                    : 0x1a0u;
            }
        }
        dpu(reg, value);
    }
    if (has_bias) {
        rdma(0x500c, wout - 1u);
        rdma(0x5010, band.out_rows - 1u);
        rdma(0x5014, aligned_n - 1u);
        rdma(0x5018, 0u);
        rdma(0x501c, 2u);
        rdma(0x5020, static_cast<std::uint32_t>(bias_addr));
        rdma(0x5028, 0u);
        rdma(0x502c, 0u);
        rdma(0x5034, 1u);
        rdma(0x5038, 0u);
        rdma(0x5040, 0u);
        rdma(0x5044, depthwise ? 0x17856u : 0x17850u);
        rdma(0x5048, 0u);
        rdma(0x504c, 0u);
        rdma(0x5064, 0u);
        rdma(0x5068, 0x01010101u);
        rdma(0x506c, 0u);
    }

    RawTask task;
    task.body = std::move(body);
    task.op_idx = 1u;
    task.enable_mask = has_bias ? 0x1du : 0x0du;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = task.enable_mask;
    const double input_bytes =
        static_cast<double>(band.in_rows) * job.w *
        (compact_c3 ? 3.0 : static_cast<double>(cin_task)) * 2.0;
    const double weight_bytes =
        depthwise
            ? static_cast<double>(cout_task) * taps * 2.0
            : static_cast<double>(cout_task) *
                  (compact_c3 ? 8.0 : static_cast<double>(cin_task)) *
                  taps * 2.0;
    const double output_bytes =
        static_cast<double>(aligned_n) * band.out_rows * wout * 2.0;
    task.cost = std::max(1.0, input_bytes + weight_bytes + output_bytes);
    ProgramAccess::append(program, std::move(task));
}

}  // namespace

void encode_conv2d(Program& program, const Conv2dJob& job) {
    if (job.input == nullptr || job.weight == nullptr ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 convolution buffers are required");
    }
    if (job.h == 0 || job.w == 0 || job.cin == 0 || job.cout == 0 ||
        job.kernel == 0 || job.stride == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 convolution geometry must be non-zero");
    }
    if (job.kernel > 7u || job.stride > 15u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution kernel/stride is out of range");
    }
    if (job.pad_top > 15u || job.pad_left > 15u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution padding exceeds its 4-bit field");
    }
    if (job.silu_scaled || job.silu_scaled_keep) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 scaled SiLU is not implemented");
    }
    if (job.depthwise && job.cin != job.cout) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 depthwise convolution requires cin == cout");
    }
    if (job.compact_c3 && (job.cin != 3u || job.depthwise)) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 compact C3 convolution requires cin==3 and dense mode");
    }
    const bool compact_c3 = job.compact_c3;
    const bool depthwise = job.depthwise;
    // fp16 depthwise tasks use a fixed 32-channel weight atom. A final
    // 24-channel group is invalid on the hardware (its tap stride is
    // misread), so process that tail as a full 32-channel tile with a
    // zero-padded input copy and zero-padded weights.
    const bool depthwise_tail24 = depthwise && (job.cin % 32u == 24u);
    if (compact_c3) {
        if (job.cout % 8u != 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 compact C3 requires cout % 8 == 0");
        }
        if (job.w % 8u != 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 compact C3 requires W % 8 == 0");
        }
    } else {
        if (job.cin % 8u != 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution requires cin % 8 == 0");
        }
        if (job.cout % 4u != 0) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution requires cout % 4 == 0");
        }
    }
    if (!compact_c3 && !depthwise && job.cin > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution input channels exceed 4096");
    }
    const std::uint64_t padded_h =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t padded_w =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    if (padded_h < job.kernel || padded_w < job.kernel) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 convolution kernel is larger than the padded input");
    }
    const std::uint64_t hout64 = (padded_h - job.kernel) / job.stride + 1u;
    const std::uint64_t wout64 = (padded_w - job.kernel) / job.stride + 1u;
    if (hout64 > kMaxCubeField + 1u || wout64 > kMaxCubeField + 1u ||
        job.h > 8192u || job.w > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution geometry exceeds the cube fields");
    }
    const std::uint32_t hout = static_cast<std::uint32_t>(hout64);
    const std::uint32_t wout = static_cast<std::uint32_t>(wout64);
    if (!compact_c3 && job.h < 4u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 dense convolution requires H >= 4");
    }
    // The DPU conv output plane is 4-pixel aligned, but the library's RK3588
    // feature store is not plane padded.  Keep the unpadded layout by only
    // accepting shapes whose input/output planes are already 4-pixel aligned
    // (all YOLO feature maps satisfy this).
    if ((hout * wout) % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution requires (Hout*Wout) % 4 == 0");
    }
    if (!compact_c3 && (job.h * job.w) % 4u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution requires (H*W) % 4 == 0");
    }

    const std::uint32_t taps = job.kernel * job.kernel;
    const std::uint32_t cin_pad = compact_c3 ? 8u : job.cin;
    const std::uint32_t walign = align8(job.w);
    const std::uint64_t input_bytes =
        compact_c3
            ? static_cast<std::uint64_t>(walign) * 3u * job.h * 2u
            : static_cast<std::uint64_t>(job.cin) * job.h * job.w * 2u;
    const std::uint64_t weight_bytes =
        depthwise
            ? static_cast<std::uint64_t>(
                  depthwise_tail24 ? job.cin + 8u : job.cin) * taps * 2u
            : static_cast<std::uint64_t>(job.cout) * cin_pad * taps * 2u;
    const std::uint64_t output_bytes =
        static_cast<std::uint64_t>(job.cout) * hout * wout * 2u;
    if (!job.input->valid() || !job.weight->valid() ||
        !job.output->valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 convolution buffers are not valid");
    }
    if (job.input->size_bytes() < input_bytes ||
        job.weight->size_bytes() < weight_bytes ||
        job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 convolution buffer is smaller than its logical tensor");
    }
    const std::uint64_t input_addr =
        checked_addr(*job.input, "convolution input");
    const std::uint64_t weight_addr =
        checked_addr(*job.weight, "convolution weight");
    const std::uint64_t output_addr =
        checked_addr(*job.output, "convolution output");
    require_region(input_addr, input_bytes, "convolution input");
    require_region(weight_addr, weight_bytes, "convolution weight");
    require_region(output_addr, output_bytes, "convolution output");

    const bool has_residual = job.residual != nullptr;
    std::uint64_t residual_addr = 0;
    if (has_residual) {
        if (!job.residual->valid()) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 convolution residual buffer is not valid");
        }
        if (job.cout % 8u != 0u) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 fused conv residual Add requires cout % 8 == 0");
        }
        if (job.residual->size_bytes() < output_bytes) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 convolution residual buffer is smaller than its logical tensor");
        }
        residual_addr = checked_addr(*job.residual, "convolution residual");
        require_region(residual_addr, output_bytes, "convolution residual");
    }

    const bool has_bias = job.bias != nullptr;
    std::uint64_t bias_addr = 0;
    // The padded 32-channel tail tile reads 8 extra bias values that produce
    // discarded padding outputs; require the bias buffer to cover them.
    const std::uint64_t bias_values =
        depthwise_tail24 ? static_cast<std::uint64_t>(job.cout + 8u)
                         : static_cast<std::uint64_t>(job.cout);
    if (has_bias) {
        if (!job.bias->valid() || job.bias->size_bytes() < bias_values * 4u) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 convolution bias buffer is smaller than N floats");
        }
        bias_addr = checked_addr(*job.bias, "convolution bias");
        require_region(bias_addr, bias_values * 4u, "convolution bias");
    }
    const bool silu = job.activation == Activation::SiLU;
    if (!silu && job.activation != Activation::None) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution activation is not supported");
    }
    if (job.silu_direct_offset) {
        if (!silu) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 direct-offset SiLU requires SiLU activation");
        }
        if (job.silu_scaled || job.silu_scaled_keep) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 direct-offset SiLU cannot be scaled");
        }
    }
    const bool direct_silu = silu && job.silu_direct_offset;
    if (job.silu_direct_wide && !direct_silu) {
        throw Error(ErrorCode::InvalidArgument,
                    "wide direct-offset SiLU requires silu_direct_offset");
    }
    if (job.silu_direct_mid && !direct_silu) {
        throw Error(ErrorCode::InvalidArgument,
                    "mid direct-offset SiLU requires silu_direct_offset");
    }
    if (job.silu_direct_mid && job.silu_direct_wide) {
        throw Error(ErrorCode::InvalidArgument,
                    "mid and wide direct-offset SiLU LUTs are mutually exclusive");
    }
    if (job.silu_direct_q6 && !direct_silu) {
        throw Error(ErrorCode::InvalidArgument,
                    "Q6 direct-offset SiLU requires silu_direct_offset");
    }
    if (job.silu_direct_q6 &&
        (job.silu_direct_mid || job.silu_direct_wide)) {
        throw Error(ErrorCode::InvalidArgument,
                    "Q6 and mid/wide direct-offset SiLU LUTs are mutually exclusive");
    }
    const bool legacy_silu = silu && !direct_silu;
    const bool direct_wide = direct_silu && job.silu_direct_wide;
    const bool direct_mid = direct_silu && job.silu_direct_mid;
    const bool direct_q6 = direct_silu && job.silu_direct_q6;
    const void* silu_lut_ptr =
        direct_silu ? static_cast<const void*>(
                          direct_q6 ? kSiluDirectQ6Lut
                                    : (direct_mid ? kSiluDirectMidLut
                                                  : (direct_wide ? kSiluDirectWideLut
                                                                 : kSiluDirectLut)))
                    : static_cast<const void*>(kSiluLut);

    const auto device = ProgramAccess::state(program).device;
    // Tasks write whole channel atoms (16 for dense, 32 for depthwise), so
    // both the intermediate FP32 buffer and a directly written FP16 output
    // need room for the padded channel count.
    const std::uint32_t atom = depthwise ? 32u : 16u;
    const std::uint32_t storage_cout = ((job.cout + atom - 1u) / atom) * atom;
    if (!legacy_silu) {
        const std::uint64_t required_output_bytes =
            static_cast<std::uint64_t>(storage_cout) * hout * wout * 2u;
        if (job.output->size_bytes() < required_output_bytes) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 convolution output buffer lacks channel-atom padding");
        }
    }
    Buffer intermediate;
    std::uint64_t intermediate_addr = 0;
    if (legacy_silu) {
        const std::uint64_t intermediate_bytes =
            static_cast<std::uint64_t>(storage_cout) * hout * wout * 4u;
        if (intermediate_bytes > kAddressLimit) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution SiLU intermediate is too large");
        }
        intermediate = DeviceAccess::allocate(device, intermediate_bytes, 0);
        intermediate_addr = checked_addr(intermediate, "convolution intermediate");
        require_region(intermediate_addr, intermediate_bytes,
                       "convolution intermediate");
    }
    Buffer conv_fp16_temp;
    std::uint64_t conv_fp16_temp_addr = 0;
    if (has_residual) {
        const std::uint64_t temp_bytes =
            static_cast<std::uint64_t>(storage_cout) * hout * wout * 2u;
        if (temp_bytes > kAddressLimit) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 fused conv residual intermediate is too large");
        }
        conv_fp16_temp = DeviceAccess::allocate(device, temp_bytes, 0);
        conv_fp16_temp_addr =
            checked_addr(conv_fp16_temp,
                         "convolution fused residual intermediate");
        require_region(conv_fp16_temp_addr, temp_bytes,
                       "convolution fused residual intermediate");
    }

    struct Tile {
        std::uint32_t c0 = 0;
        std::uint32_t ct = 0;
        // The 24-channel tail tile reads a 32-channel zero-padded copy of the
        // input instead of the original feature.
        bool tail_input = false;
    };
    std::vector<Tile> tiles;
    std::uint32_t c_effective = job.cin;  // used for band row sizing
    std::uint64_t plan_weight_bytes = weight_bytes;
    bool dense_channel_tiles = false;
    if (depthwise_tail24) {
        // Full 32-channel groups plus a padded 32-channel tail tile. The
        // tail tile writes 32 channels at c0 = C - 24; the logical output
        // storage is already align32(C) for depthwise, so the extra 8
        // channels stay inside the existing output padding.
        const std::uint32_t full_end = job.cin - 24u;
        for (std::uint32_t c0 = 0; c0 < full_end; c0 += 32u) {
            tiles.push_back(Tile{c0, 32u, false});
        }
        tiles.push_back(Tile{job.cin - 24u, 32u, true});
        c_effective = 32u;
        plan_weight_bytes = 32u * taps * 2u;
    } else if (depthwise) {
        // Depthwise tasks use 32-channel channel tiles when a single task
        // would need spatial banding; small inputs stay in one task.
        bool single_band = true;
        if (job.cin > 32u) {
            const std::uint32_t wreq_full = std::min<std::uint32_t>(
                3u, std::max<std::uint32_t>(
                        1u, ceil_div(weight_bytes, kCbufBankBytes)));
            const std::uint64_t row_full =
                static_cast<std::uint64_t>(job.w) * job.cin * 2u;
            const std::uint64_t cap_full =
                (static_cast<std::uint64_t>(kCbufBanks - wreq_full) *
                 kCbufBankBytes) /
                row_full;
            single_band = static_cast<std::uint64_t>(job.h) <= cap_full;
        }
        if (single_band) {
            tiles.push_back(Tile{0u, job.cin});
            c_effective = job.cin;
        } else {
            for (std::uint32_t c0 = 0; c0 < job.cin; c0 += 32u) {
                const std::uint32_t ct = std::min(32u, job.cin - c0);
                if (ct % 8u != 0) {
                    throw Error(ErrorCode::Unsupported,
                                "RK3588 depthwise channel tile is not a multiple of 8");
                }
                tiles.push_back(Tile{c0, ct});
            }
            c_effective = std::min(32u, job.cin);
            plan_weight_bytes =
                static_cast<std::uint64_t>(c_effective) * taps * 2u;
        }
    } else {
        tiles.push_back(Tile{0u, job.cout});
        c_effective = job.cin;
    }

    // The padded tail tile reads a private 32-channel copy of the last 24
    // input channels plus 8 zero channels. The real channels are refreshed
    // by a device copy before every invocation; the zero tail is initialized
    // once here.
    Buffer tail_input;
    std::uint64_t tail_input_addr = 0;
    if (depthwise_tail24) {
        const std::uint64_t plane_bytes =
            static_cast<std::uint64_t>(job.h) * job.w * 16u;
        const std::uint64_t temp_bytes = 4u * plane_bytes;
        if (temp_bytes > kAddressLimit) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution padded tail input is too large");
        }
        tail_input = DeviceAccess::allocate(
            device, static_cast<std::size_t>(temp_bytes), 0);
        tail_input_addr =
            checked_addr(tail_input, "convolution padded tail input");
        require_region(tail_input_addr, temp_bytes,
                       "convolution padded tail input");
        ProgramAccess::retain(program, tail_input);
        std::vector<std::uint8_t> zeros(static_cast<std::size_t>(plane_bytes),
                                        0u);
        tail_input.write(zeros.data(), zeros.size(),
                         static_cast<std::size_t>(3u * plane_bytes));
    }

    std::uint32_t weight_req = 1u;
    if (compact_c3) {
        weight_req = std::min<std::uint32_t>(
            3u, std::max<std::uint32_t>(
                    1u, ceil_div(plan_weight_bytes, kCbufBankBytes)));
    } else if (!depthwise) {
        const std::uint64_t atom_weight_bytes =
            static_cast<std::uint64_t>(std::min(16u, job.cout)) * job.cin *
            taps * 2u;
        weight_req = std::max<std::uint32_t>(
            3u, ceil_div(atom_weight_bytes, kCbufBankBytes));
    }
    if (weight_req >= kCbufBanks) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution weight atom exceeds the CBUF budget");
    }
    BandPlan plan = plan_bands(
        job, hout, weight_req, compact_c3, depthwise, c_effective);

    // Dense output channels are stored in 16-channel weight groups.  When
    // there are only one or two spatial bands, splitting the output into up
    // to three balanced tiles lets the free cores work on independent output
    // channel slices instead of leaving cores idle.
    // Output-channel tiling re-reads the input feature for every tile.  For
    // 1x1 layers that is only worthwhile when the weights dominate the
    // feature bytes (for example the attention QK convolution 32->400 at
    // 20x20); input-heavy 1x1 layers keep their spatial band plan.
    if (!depthwise && !compact_c3 &&
        job.cout % 16u == 0u && job.cout >= 128u &&
        (plan.bands.size() <= 2u ||
         (plan.bands.size() <= 4u && plan.bands.size() % 3u != 0u)) &&
        (job.kernel > 1u || weight_bytes * 2u > input_bytes)) {
        const std::uint32_t units = job.cout / 16u;
        const std::uint32_t ntiles = 3u;
        tiles.clear();
        std::uint32_t c0 = 0;
        for (std::uint32_t i = 0; i < ntiles; ++i) {
            const std::uint32_t unit_count =
                units / ntiles + (i < units % ntiles ? 1u : 0u);
            tiles.push_back(Tile{c0, unit_count * 16u});
            c0 += unit_count * 16u;
        }
        dense_channel_tiles = true;
    }

    // A CBUF plan only creates multiple bands when the feature does not fit
    // one band.  Large dense convolutions that still have fewer than three
    // bands would leave NPU cores idle; refine their output-row bands into
    // three balanced bands so all cores participate.  Output-channel tiling
    // already fills the cores and is left unchanged.
    const std::uint64_t conv_macs =
        static_cast<std::uint64_t>(job.cin) * job.cout * taps * hout * wout;
    // Large single-band convolutions get three spatial bands.  In the
    // 25-50M MAC range only layers whose weights are lighter than half of
    // their input feature are refined: the small 80x80/40x40 k3 layers,
    // not the 256->256 1x1 layers whose weight traffic dominates.
    const bool light_weight = weight_bytes * 2u <= input_bytes;
    const bool light_weight_band =
        plan.bands.size() == 1u &&
        conv_macs >= 25u * 1000u * 1000u && conv_macs < 50u * 1000u * 1000u &&
        light_weight;
    // Two-band plans leave the third core idle. Weight-light layers from
    // 10M MACs up gain from a third balanced band (the 40x40 128->64/80 1x1
    // layers); weight-heavy layers keep the 100M threshold because each
    // extra band re-reads the weights.
    const bool light_weight_two_band =
        plan.bands.size() == 2u &&
        conv_macs >= 10u * 1000u * 1000u && light_weight;
    const bool refine_bands =
        (plan.bands.size() == 1u &&
         conv_macs >= 50u * 1000u * 1000u) ||
        light_weight_band ||
        light_weight_two_band ||
        (plan.bands.size() == 2u &&
         conv_macs >= 100u * 1000u * 1000u);
    // Plans with more than three bands can also leave the cores unbalanced
    // (for example 5 bands on three cores gives core loads 2/2/1).  Re-plan
    // weight-light layers to the next multiple of three band count, up to 18
    // bands, when an exact balanced plan exists.
    const bool balance_bands =
        plan.bands.size() > 3u && plan.bands.size() <= 14u &&
        plan.bands.size() % 3u != 0u && light_weight;
    if (!depthwise && !compact_c3 && !dense_channel_tiles &&
        tiles.size() == 1u && (refine_bands || balance_bands)) {
        const std::uint32_t first_target = refine_bands
            ? 3u
            : static_cast<std::uint32_t>(
                  ((plan.bands.size() + 3u) / 3u) * 3u);
        const std::uint32_t last_target = refine_bands ? 3u : 18u;
        bool replaced = false;
        for (std::uint32_t target = first_target;
             target <= last_target && !replaced; target += 3u) {
            BandPlan best;
            bool found = false;
            std::uint32_t lo = job.kernel;
            std::uint32_t hi = plan.cap_rows;
            while (lo <= hi) {
                const std::uint32_t mid = lo + (hi - lo + 1u) / 2u;
                BandPlan trial;
                bool ok = false;
                try {
                    trial = plan_bands(job, hout, weight_req, compact_c3,
                                       depthwise, c_effective, mid);
                    ok = trial.bands.size() >= target;
                } catch (const Error&) {
                    ok = false;
                }
                if (ok) {
                    if (trial.bands.size() == target) {
                        best = std::move(trial);
                        found = true;
                    }
                    lo = mid + 1u;
                } else {
                    if (mid == 0u) break;
                    hi = mid - 1u;
                }
            }
            if (found) {
                plan = std::move(best);
                replaced = true;
            }
        }
    }

    // Fused-SiLU output is produced as FP32 and converted to FP16 after all
    // convolution bands complete.  For large outputs, split the conversion
    // into independent 16-channel bands so it can use the spare cores.
    std::vector<Tile> convert_tiles;
    if (legacy_silu && job.cout >= 16u && job.cout % 8u == 0u &&
        static_cast<std::uint64_t>(job.cout) * hout * wout >=
            200u * 1024u) {
        const std::uint32_t units = job.cout / 8u;
        const std::uint32_t ntiles = std::min<std::uint32_t>(3u, units);
        if (ntiles >= 2u) {
            std::uint32_t c0 = 0;
            for (std::uint32_t i = 0; i < ntiles; ++i) {
                const std::uint32_t unit_count =
                    units / ntiles + (i < units % ntiles ? 1u : 0u);
                convert_tiles.push_back(Tile{c0, unit_count * 8u});
                c0 += unit_count * 8u;
            }
        }
    }

    if (silu) {
        // LUT-using jobs are submitted in PC-only mode (flags 0x1).
        ProgramAccess::state(program).job_flags = 1u;
    }
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.weight);
    ProgramAccess::retain(program, *job.output);
    if (has_bias) {
        ProgramAccess::retain(program, *job.bias);
    }
    if (has_residual) {
        ProgramAccess::retain(program, *job.residual);
        ProgramAccess::retain(program, conv_fp16_temp);
    }

    const std::uint64_t full_plane_stride =
        static_cast<std::uint64_t>(hout) * wout * 16u;
    const std::uint64_t conv_dest_addr =
        legacy_silu ? intermediate_addr
                    : (has_residual ? conv_fp16_temp_addr : output_addr);
    const std::uint32_t band_count =
        static_cast<std::uint32_t>(plan.bands.size());
    // The vendor keeps one CBUF split for the whole operator (sized for the
    // largest band) instead of shrinking data banks for the last band.
    std::uint32_t max_in_rows = 0;
    for (const Band& band : plan.bands) {
        max_in_rows = std::max(max_in_rows, band.in_rows);
    }
    const std::uint64_t max_band_input_bytes =
        compact_c3
            ? static_cast<std::uint64_t>(walign) * max_in_rows * 32u
            : static_cast<std::uint64_t>(max_in_rows) * job.w *
                  c_effective * 2u;
    const std::uint32_t data_banks =
        std::max(1u, ceil_div(max_band_input_bytes, kCbufBankBytes));
    if (data_banks > kCbufBanks - 1u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution band exceeds the CBUF budget");
    }
    const std::uint32_t weight_banks = kCbufBanks - data_banks;

    struct ConvOutputRegion {
        std::uint32_t c0;
        std::uint32_t ct;
        std::uint32_t out_start;
        std::uint32_t out_rows;
    };
    std::vector<ConvOutputRegion> conv_regions;
    bool fuse_convert = false;
    bool can_parallel = false;
    bool parallel_lut_prefix = false;
    std::uint32_t lut_prefix_limit = 0;
    bool serial_lut_pending = false;
    std::uint32_t lut_conv_index = 0;

    auto emit_band_tasks = [&](std::size_t band_begin, std::size_t band_end) {
    for (std::size_t bi = band_begin; bi < band_end; ++bi) {
        const Band& band = plan.bands[bi];
        const std::uint64_t band_in_ptr =
            compact_c3
                ? input_addr + static_cast<std::uint64_t>(band.in_start) *
                                   walign * 3u * 2u
                : input_addr + static_cast<std::uint64_t>(band.in_start) *
                                   job.w * 16u;
        const std::uint64_t band_out_base =
            conv_dest_addr +
            static_cast<std::uint64_t>(band.out_start) * wout * 16u;
        if (full_plane_stride > 0xffffffffu) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 convolution stride field overflows");
        }
        for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
            const std::size_t tile_index =
                dense_channel_tiles ? (ti + bi) % tiles.size() : ti;
            const Tile& tile = tiles[tile_index];
            const std::uint32_t cin_task =
                compact_c3 ? 3u : (depthwise ? tile.ct : job.cin);
            const std::uint32_t cout_task = tile.ct;
            const std::uint32_t grains =
                grains_for(job, plan, band, compact_c3, band_count, cin_task);
            const std::uint32_t entries =
                compact_c3
                    ? walign * band.in_rows
                    : ceil_div(static_cast<std::uint64_t>(job.w) * cin_task,
                               32u);
            std::uint64_t in_ptr = band_in_ptr;
            std::uint64_t weight_ptr = weight_addr;
            std::uint64_t bias_ptr = bias_addr;
            std::uint64_t out_ptr = band_out_base;
            if (depthwise) {
                const std::uint64_t input_plane_bytes =
                    static_cast<std::uint64_t>(job.h) * job.w * 16u;
                if (tile.tail_input) {
                    in_ptr = tail_input_addr +
                             static_cast<std::uint64_t>(band.in_start) *
                                 job.w * 16u;
                } else {
                    in_ptr += static_cast<std::uint64_t>(tile.c0 / 8u) *
                              input_plane_bytes;
                }
                weight_ptr += static_cast<std::uint64_t>(tile.c0) * taps * 2u;
                bias_ptr += static_cast<std::uint64_t>(tile.c0) * 4u;
                const std::uint64_t out_channel_bytes =
                    legacy_silu ? static_cast<std::uint64_t>(tile.c0 / 4u) *
                                      full_plane_stride
                                : static_cast<std::uint64_t>(tile.c0 / 8u) *
                                      full_plane_stride;
                out_ptr += out_channel_bytes;
            } else if (dense_channel_tiles) {
                weight_ptr += static_cast<std::uint64_t>(tile.c0) *
                              job.cin * taps * 2u;
                bias_ptr += static_cast<std::uint64_t>(tile.c0) * 4u;
                out_ptr +=
                    legacy_silu ? static_cast<std::uint64_t>(tile.c0 / 4u) *
                                      full_plane_stride
                                : static_cast<std::uint64_t>(tile.c0 / 8u) *
                                      full_plane_stride;
            }
            const std::uint64_t actual_band_input_bytes =
                compact_c3
                    ? static_cast<std::uint64_t>(walign) * band.in_rows * 3u * 2u
                    : static_cast<std::uint64_t>(band.in_rows) * job.w *
                          cin_task * 2u;
            if (in_ptr + actual_band_input_bytes > kAddressLimit ||
                out_ptr >= kAddressLimit || weight_ptr >= kAddressLimit ||
                (has_bias && bias_ptr >= kAddressLimit)) {
                throw Error(ErrorCode::Unsupported,
                            "RK3588 convolution band pointer is outside the 32-bit window");
            }
            if (entries * wout * band.out_rows > 0xffffffffu) {
                throw Error(ErrorCode::Unsupported,
                            "RK3588 convolution entry field overflows");
            }
            const bool load_lut =
                silu && ((can_parallel && parallel_lut_prefix &&
                          lut_conv_index < lut_prefix_limit) ||
                         (!can_parallel && serial_lut_pending &&
                          lut_conv_index == 0u));
            build_conv_task(program, job, band, weight_banks, data_banks,
                            in_ptr, weight_ptr, out_ptr, bias_ptr, has_bias,
                            silu, depthwise, compact_c3, hout, wout, grains,
                            entries, cin_task, cout_task, load_lut);
            ++lut_conv_index;
            if (fuse_convert || has_residual) {
                conv_regions.push_back(ConvOutputRegion{
                    tile.c0, cout_task, band.out_start, band.out_rows});
            }
        }
    }

    };

    if (depthwise_tail24) {
        // The copy must precede every convolution task on a core. Inside an
        // already-open parallel group a single serial copy cannot be ordered
        // per band, so reject that context rather than racing the tail read.
        if (ProgramAccess::state(program).active_parallel_group != 0u) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 padded depthwise tail cannot be emitted inside an active parallel group");
        }
        // Refresh the real 24 tail channels before any convolution task reads
        // the private padded input. The copy is a serial DPU task; the
        // convolution tasks follow it in program order and on the same core
        // chain or in a later barrier-separated parallel group.
        const std::uint64_t plane_bytes =
            static_cast<std::uint64_t>(job.h) * job.w * 16u;
        const std::uint64_t tail_c0 = job.cin - 24u;
        append_feature_copy(program, *job.input,
                            (tail_c0 / 8u) * plane_bytes, tail_input, 0u,
                            job.h, job.w, 24u);
    }

    const std::size_t task_count = plan.bands.size() * tiles.size();
    const bool can_begin_direct = ProgramAccess::can_begin_parallel(program);
    const bool can_parallel_direct = task_count >= 2 && can_begin_direct;
    std::uint32_t parallel_cores = 1u;
    if (task_count >= 2) {
        const auto device_state = ProgramAccess::state(program).device;
        if (!device_state || !device_state->architecture) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 convolution program has no architecture backend");
        }
        parallel_cores = std::max<std::uint32_t>(
            1u, device_state->architecture->profile().cores);
        const std::uint32_t limit = ProgramAccess::state(program).core_limit;
        if (limit != 0u) {
            parallel_cores = std::min(parallel_cores, std::max(1u, limit));
        }
    }
    // When the convolution tasks divide evenly over the participating cores,
    // each convolution task's matching FP32->FP16 conversion task lands on
    // the same core immediately after it.  This also works for spatial row
    // bands (the conversion task covers exactly the rows of that band) and
    // for combined band/channel-tile regions, so the matching conversions can
    // run inside the convolution's own parallel group instead of a separate
    // barrier slice.  Row-band geometry requires the plane's pixel count to
    // stay aligned to the hardware's 4-pixel granularity, which holds when
    // the row width is a multiple of four.
    const bool band_alignment_ok =
        plan.bands.size() == 1u || wout % 4u == 0u;
    // Legacy SiLU convolutions with many spatial bands normally run one
    // FP32->FP16 conversion task per band.  Group contiguous bands into one
    // lane per core and convert the whole lane's row range once at the end of
    // that lane: the lanes stay independent (disjoint output rows) so the
    // Program merges them into one slice with a chain per core, while the
    // conversion task count drops from one per band to one per core (for
    // example yolo's 640x640 C=3 stem: 40 conversions -> 3).
    if (legacy_silu && !has_residual && can_parallel_direct &&
        tiles.size() == 1u && plan.bands.size() >= 8u &&
        parallel_cores >= 2u &&
        !ProgramAccess::batch_or_group_open(program) &&
        ProgramAccess::can_begin_parallel(program)) {
        const std::uint32_t lanes = std::min<std::uint32_t>(
            parallel_cores, static_cast<std::uint32_t>(plan.bands.size()));
        const bool saved_can_parallel = can_parallel;
        program.begin_parallel_batch();
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            const std::size_t bi0 =
                static_cast<std::size_t>(lane) * plan.bands.size() / lanes;
            const std::size_t bi1 =
                static_cast<std::size_t>(lane + 1u) * plan.bands.size() / lanes;
            program.begin_batch_lane();
            can_parallel = true;
            parallel_lut_prefix = true;
            lut_prefix_limit = 1u;
            lut_conv_index = 0u;
            emit_band_tasks(bi0, bi1);
            const Band& first = plan.bands[bi0];
            const Band& last = plan.bands[bi1 - 1u];
            const std::uint32_t out_start = first.out_start;
            const std::uint32_t out_rows =
                last.out_start + last.out_rows - out_start;
            const std::uint64_t row_offset =
                static_cast<std::uint64_t>(out_start) * wout * 16u;
            append_fp32_to_fp16_convert(
                program, intermediate, intermediate_addr + row_offset,
                *job.output, output_addr + row_offset, out_rows, wout,
                job.cout, hout);
            program.end_batch_lane();
        }
        program.end_parallel_batch();
        can_parallel = saved_can_parallel;
        return;
    }
    // Round-robin assignment puts conversion i on the same core as
    // convolution i only when the number of tasks between the convolution
    // block and the conversion block is a multiple of the core count.  A few
    // tiny scratch copy tasks fill the gap when it is not.
    const std::uint32_t pad_tasks =
        parallel_cores == 0u
            ? 0u
            : (parallel_cores - task_count % parallel_cores) %
                  parallel_cores;
    const bool fuse_shape_ok =
        legacy_silu && task_count >= 2u && band_alignment_ok &&
        job.cout % 8u == 0u && parallel_cores >= 1u &&
        pad_tasks < parallel_cores;
    // Fused residual Add: convert each conv band into a private FP16 region,
    // then add the residual and write the graph output.  The converter and
    // the matching add share the parallel group (round-robin places them on
    // the same core in order), so no separate serial Add slice is emitted.
    const bool add_fuse_ok =
        has_residual && task_count >= 2u && band_alignment_ok &&
        parallel_cores >= 1u && pad_tasks < parallel_cores;
    // A parallel group immediately after a PPU task would end the preceding
    // serial slice in the PPU, forcing the driver's ~100 ms cleanup reset.
    // When a large convolution is blocked only by such a boundary, a tiny
    // serial DPU copy first makes that slice end in a non-PPU task; the
    // convolution and its fused conversions can then run on all cores.  A
    // direct-offset SiLU convolution has no FP32 intermediate, so it bridges
    // through the scratch buffer instead.
    const bool bridge_ppu =
        (fuse_shape_ok || (direct_silu && task_count >= 2u)) &&
        !can_parallel_direct && parallel_cores >= 2u &&
        conv_macs >= 40u * 1000u * 1000u;
    if (bridge_ppu) {
        if (legacy_silu) {
            append_feature_copy(program, intermediate, 0u, intermediate, 16u,
                                1u, 1u, 8u);
        } else {
            (void)ProgramAccess::lut_scratch_address(program, 2u, 16u);
            const Buffer& scratch = ProgramAccess::state(program).lut_scratch;
            append_feature_copy(program, scratch, 0u, scratch, 16u,
                                1u, 1u, 8u);
        }
    }
    can_parallel = can_parallel_direct;
    if (bridge_ppu) {
        can_parallel = ProgramAccess::can_begin_parallel(program);
    }
    if (can_parallel) {
        if (silu) {
            parallel_lut_prefix = true;
            lut_prefix_limit =
                std::min<std::uint32_t>(task_count, parallel_cores);
        }
    } else if (silu) {
        serial_lut_pending =
            ProgramAccess::state(program).core0_lut != silu_lut_ptr;
    }
    fuse_convert = fuse_shape_ok && can_parallel;
    // A residual Add is fused into the convolution's parallel group when the
    // conv already produces per-band/per-tile tasks.  Convert each region into
    // a private FP16 buffer, then add the residual per 8-channel group and
    // write the graph output.  Tiny pad copies keep each core's
    // conv -> convert -> add chain in order without an extra submission.
    std::vector<std::uint32_t> region_groups;
    bool region_groups_ok = false;
    if (has_residual) {
        region_groups.reserve(task_count);
        bool ok = true;
        for (std::size_t bi = 0; bi < plan.bands.size() && ok; ++bi) {
            for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
                const std::size_t tile_index =
                    dense_channel_tiles ? (ti + bi) % tiles.size() : ti;
                const std::uint32_t ct = tiles[tile_index].ct;
                if (ct == 0u || ct % 8u != 0u) {
                    ok = false;
                    break;
                }
                region_groups.push_back(ct / 8u);
            }
        }
        region_groups_ok = ok && region_groups.size() == task_count;
    }
    const bool add_fuse_in_group =
        add_fuse_ok && can_parallel && region_groups_ok &&
        (!legacy_silu || fuse_convert);
    std::uint64_t pad_slots_needed = 0;
    if (can_parallel) {
        if (fuse_convert) pad_slots_needed += pad_tasks;
        if (add_fuse_in_group) pad_slots_needed += pad_tasks;
    }
    if (pad_slots_needed > 0xffffffffu) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution pad task count overflows");
    }
    if (pad_slots_needed > 0u) {
        (void)ProgramAccess::lut_scratch_address(
            program, static_cast<std::uint32_t>(pad_slots_needed), 16u);
    }
    const std::uint32_t pad_slot_limit =
        static_cast<std::uint32_t>(pad_slots_needed);
    std::uint32_t pad_slot = 0;
    auto emit_pad = [&]() {
        if (pad_slot >= pad_slot_limit) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 convolution pad task budget exceeded");
        }
        const Buffer& scratch = ProgramAccess::state(program).lut_scratch;
        append_feature_copy(program, scratch, pad_slot * 16u,
                            scratch, pad_slot * 16u, 1u, 1u, 8u);
        ++pad_slot;
    };
    bool fused_add_emitted = false;

    if (can_parallel) {
        ParallelScope parallel_scope(program);
        emit_band_tasks(0u, plan.bands.size());
        if (fuse_convert) {
            for (std::uint32_t pad = 0; pad < pad_tasks; ++pad) emit_pad();
            if (conv_regions.size() != task_count) {
                throw Error(ErrorCode::InvalidState,
                            "RK3588 convolution region list is incomplete");
            }
            for (const ConvOutputRegion& region : conv_regions) {
                const std::uint64_t row_offset =
                    static_cast<std::uint64_t>(region.out_start) * wout * 16u;
                const std::uint64_t intermediate_region =
                    intermediate_addr +
                    static_cast<std::uint64_t>(region.c0 / 4u) *
                        full_plane_stride +
                    row_offset;
                const std::uint64_t conversion_dest =
                    has_residual ? conv_fp16_temp_addr : output_addr;
                const std::uint64_t fp16_region =
                    conversion_dest +
                    static_cast<std::uint64_t>(region.c0 / 8u) *
                        full_plane_stride +
                    row_offset;
                const Buffer* convert_out =
                    has_residual ? &conv_fp16_temp : job.output;
                append_fp32_to_fp16_convert(
                    program, intermediate, intermediate_region, *convert_out,
                    fp16_region, region.out_rows, wout, region.ct, hout);
            }
        }
        if (add_fuse_in_group) {
            bool ok = conv_regions.size() == task_count && region_groups_ok;
            for (std::size_t i = 0; ok && i < conv_regions.size(); ++i) {
                if (conv_regions[i].ct == 0u ||
                    conv_regions[i].ct % 8u != 0u ||
                    conv_regions[i].ct / 8u != region_groups[i])
                    ok = false;
            }
            if (ok) {
                // One EW Add task per band/tile covers all of its 8-channel
                // planes with the full-plane stride; the previous per-plane
                // loop emitted dozens of tiny add tasks for wide outputs.
                for (std::uint32_t pad = 0; pad < pad_tasks; ++pad) emit_pad();
                for (const ConvOutputRegion& region : conv_regions) {
                    const std::uint64_t row_offset =
                        static_cast<std::uint64_t>(region.out_start) *
                        wout * 16u;
                    const std::uint64_t offset =
                        static_cast<std::uint64_t>(region.c0 / 8u) *
                            full_plane_stride +
                        row_offset;
                    const std::uint64_t view_bytes =
                        (static_cast<std::uint64_t>(region.ct / 8u) - 1u) *
                            full_plane_stride +
                        static_cast<std::uint64_t>(region.out_rows) *
                            wout * 16u;
                    Buffer a = DeviceAccess::view(conv_fp16_temp, offset,
                                                  view_bytes);
                    Buffer b = DeviceAccess::view(*job.residual, offset,
                                                  view_bytes);
                    Buffer c = DeviceAccess::view(*job.output, offset,
                                                  view_bytes);
                    ElementwiseJob add;
                    add.input_a = &a;
                    add.input_b = &b;
                    add.output = &c;
                    add.h = region.out_rows;
                    add.w = wout;
                    add.c = region.ct;
                    add.op = ElementwiseOp::Add;
                    add.plane_stride_bytes = static_cast<std::uint32_t>(
                        full_plane_stride);
                    encode_elementwise(program, add);
                }
                fused_add_emitted = true;
            }
        }
    } else {
        emit_band_tasks(0u, plan.bands.size());
        if (serial_lut_pending) {
            ProgramAccess::state(program).core0_lut = silu_lut_ptr;
        }
    }

    if (legacy_silu && !fuse_convert) {
        const std::uint64_t conversion_dest =
            has_residual ? conv_fp16_temp_addr : output_addr;
        const Buffer* convert_out =
            has_residual ? &conv_fp16_temp : job.output;
        if (convert_tiles.size() >= 2u &&
            ProgramAccess::can_begin_parallel(program)) {
            ParallelScope parallel(program);
            for (const Tile& band : convert_tiles) {
                const std::uint64_t intermediate_band =
                    intermediate_addr +
                    static_cast<std::uint64_t>(band.c0 / 4u) *
                        full_plane_stride;
                const std::uint64_t output_band =
                    conversion_dest +
                    static_cast<std::uint64_t>(band.c0 / 8u) *
                        full_plane_stride;
                append_fp32_to_fp16_convert(
                    program, intermediate, intermediate_band, *convert_out,
                    output_band, hout, wout, band.ct);
            }
        } else {
            append_fp32_to_fp16_convert(program, intermediate,
                                        intermediate_addr, *convert_out,
                                        conversion_dest, hout, wout,
                                        job.cout);
        }
    }
    if (has_residual && !fused_add_emitted) {
        ElementwiseJob add;
        add.input_a = &conv_fp16_temp;
        add.input_b = job.residual;
        add.output = job.output;
        add.h = hout;
        add.w = wout;
        add.c = job.cout;
        add.op = ElementwiseOp::Add;
        encode_elementwise(program, add);
    }
    // A standalone parallel convolution group assigns its first task to
    // core 0 and that task loaded this LUT.  Preserve the tracked table so a
    // following serial task using the same LUT can skip a reload.  Groups
    // inside a Program lane batch are redistributed across cores and must
    // keep the conservative clearing done by the batch scheduler.
    ProgramState& state = ProgramAccess::state(program);
    if (can_parallel && silu && !state.batch_open &&
        state.active_parallel_group == 0u) {
        state.core0_lut = silu_lut_ptr;
    }
}

namespace {

struct ChunkFeasibility {
    bool feasible = false;
    std::uint32_t bands = 0;
};

ChunkFeasibility chunk_feasibility(const Conv2dJob& job, std::uint32_t hout,
                                   std::uint32_t wout, std::uint32_t cc) {
    (void)wout;
    ChunkFeasibility result;
    if (cc == 0 || cc % 16u != 0 || job.cout == 0 || job.stride == 0 ||
        job.kernel == 0) {
        return result;
    }
    const std::uint32_t taps = job.kernel * job.kernel;
    const std::uint64_t atom_weight_bytes =
        static_cast<std::uint64_t>(std::min(16u, job.cout)) * cc * taps * 2u;
    const std::uint32_t weight_req = std::max<std::uint32_t>(
        3u, ceil_div(atom_weight_bytes, kCbufBankBytes));
    if (weight_req >= kCbufBanks) return result;
    const std::uint32_t data_max = kCbufBanks - weight_req;
    const std::uint64_t row_bytes =
        static_cast<std::uint64_t>(job.w) * cc * 2u;
    if (row_bytes == 0) return result;
    const std::uint64_t cap_rows =
        static_cast<std::uint64_t>(data_max) * kCbufBankBytes / row_bytes;
    if (cap_rows < job.kernel) return result;
    std::uint32_t out_start = 0;
    std::uint32_t bands = 0;
    while (out_start < hout) {
        const std::int64_t start =
            static_cast<std::int64_t>(out_start) * job.stride -
            static_cast<std::int64_t>(job.pad_top);
        const std::uint32_t in_start =
            start > 0 ? static_cast<std::uint32_t>(start) : 0u;
        if (in_start >= job.h) return result;
        const std::uint32_t remaining = job.h - in_start;
        const std::uint32_t in_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(remaining, cap_rows));
        if (in_rows == 0) return result;
        const bool last = in_rows == remaining;
        const std::uint32_t pad_top_band = in_start == 0 ? job.pad_top : 0u;
        const std::uint32_t pad_bottom_band = last ? job.pad_bottom : 0u;
        const std::uint64_t span =
            static_cast<std::uint64_t>(in_rows) + pad_top_band + pad_bottom_band;
        if (span < job.kernel) return result;
        std::uint32_t out_rows = static_cast<std::uint32_t>(
            (span - job.kernel) / job.stride + 1u);
        if (out_start + out_rows > hout) out_rows = hout - out_start;
        if (out_rows == 0) return result;
        out_start += out_rows;
        ++bands;
        if (bands > 100000u) return result;
    }
    result.feasible = true;
    result.bands = bands;
    return result;
}

}  // namespace

Conv2dChannelPlan conv2d_channel_plan(const Conv2dJob& job) {
    Conv2dChannelPlan plan;
    if (job.depthwise || job.compact_c3 || job.cin < 32u ||
        job.cin % 16u != 0 || job.cout % 16u != 0) {
        return plan;
    }
    const std::uint64_t padded_h =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t padded_w =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    if (padded_h < job.kernel || padded_w < job.kernel) return plan;
    const std::uint32_t hout = static_cast<std::uint32_t>(
        (padded_h - job.kernel) / job.stride + 1u);
    const std::uint32_t wout = static_cast<std::uint32_t>(
        (padded_w - job.kernel) / job.stride + 1u);
    const ChunkFeasibility single =
        chunk_feasibility(job, hout, wout, job.cin);
    const std::uint32_t groups = job.cin / 16u;
    std::uint32_t nchunks = 1;
    if (!single.feasible) {
        if (job.cin > 128u) {
            nchunks = (job.cin + 127u) / 128u;
        } else if (job.cin > 16u) {
            nchunks = 2u;
        }
    }
    bool all_ok = false;
    while (nchunks >= 2u && nchunks <= groups) {
        all_ok = true;
        const std::uint32_t base_groups = groups / nchunks;
        const std::uint32_t rem_groups = groups % nchunks;
        std::uint32_t sum = 0;
        for (std::uint32_t i = 0; i < nchunks; ++i) {
            const std::uint32_t g = base_groups + (i < rem_groups ? 1u : 0u);
            const std::uint32_t cc = g * 16u;
            if (g == 0 ||
                !chunk_feasibility(job, hout, wout, cc).feasible) {
                all_ok = false;
                break;
            }
            sum += cc;
        }
        if (sum != job.cin) all_ok = false;
        if (all_ok) break;
        ++nchunks;
    }
    if (nchunks < 2u) {
        return plan;  // single chunk is sufficient
    }
    plan.required = true;
    if (nchunks > groups || !all_ok) {
        return plan;  // required but no valid partition
    }
    const std::uint32_t base_groups = groups / nchunks;
    const std::uint32_t rem_groups = groups % nchunks;
    for (std::uint32_t i = 0; i < nchunks; ++i) {
        const std::uint32_t g = base_groups + (i < rem_groups ? 1u : 0u);
        plan.chunks.push_back(g * 16u);
    }
    return plan;
}

}  // namespace rknpu::arch::rk3588
