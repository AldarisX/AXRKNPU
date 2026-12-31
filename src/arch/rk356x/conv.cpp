#include "arch/rk356x/encoders.hpp"
#include "arch/rk356x/silu_lut.hpp"
#include "arch/rk356x/silu_lut_scaled.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"
#include "uapi.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk356x {

using namespace rknpu::detail;

namespace {

using Word = std::uint64_t;

constexpr std::uint32_t kCbufBankBytes = 32768;
constexpr std::uint32_t kCbufBanks = 8;
constexpr std::uint32_t kSiluLutConfig[12] = {
    0x0,       0x0,       0x68,       0x50500,
    0xffffc000, 0x0,      0x0,        0x4000,
    0x0,       0x0,       0x40320000, 0x1a0,
};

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

std::uint32_t ceil_div(std::uint64_t value, std::uint64_t divisor) {
    return static_cast<std::uint32_t>((value + divisor - 1) / divisor);
}

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

RawTask make_silu_lut_loader(bool linear_only, std::uint32_t dummy_addr,
                             bool scaled) {
    RawTask task;
    task.op_idx = 1;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(584);

    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0);
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, dummy_addr);
    reg(body, kTargetDpu, 0x4024, 8);
    reg(body, kTargetDpu, 0x4030, 0);
    reg(body, kTargetDpu, 0x4034, 0);
    reg(body, kTargetDpu, 0x4038, 0);
    reg(body, kTargetDpu, 0x403c, 0x00070007);
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0);
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, 2);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, 0x00000053);
    reg(body, kTargetDpu, 0x4064, 0);
    reg(body, kTargetDpu, 0x4068, 0);
    reg(body, kTargetDpu, 0x406c, 0);
    reg(body, kTargetDpu, 0x4070, 0x00000383);
    reg(body, kTargetDpu, 0x4074, 0);
    reg(body, kTargetDpu, 0x4078, 1);
    reg(body, kTargetDpu, 0x407c, 0);
    reg(body, kTargetDpu, 0x4080, 0);
    reg(body, kTargetDpu, 0x4084, 1);
    reg(body, kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }
    reg(body, kTargetDpu, 0x40c0, 8);
    reg(body, kTargetDpu, 0x40c4, 0);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }

    reg(body, kTargetDpuRdma, 0x500c, 0);
    reg(body, kTargetDpuRdma, 0x5010, 0);
    reg(body, kTargetDpuRdma, 0x5014, 7);
    reg(body, kTargetDpuRdma, 0x5018, dummy_addr);
    reg(body, kTargetDpuRdma, 0x501c, 1);
    reg(body, kTargetDpuRdma, 0x5020, 0);
    reg(body, kTargetDpuRdma, 0x5024, 0);
    reg(body, kTargetDpuRdma, 0x5028, 1);
    reg(body, kTargetDpuRdma, 0x502c, 0);
    reg(body, kTargetDpuRdma, 0x5030, 0);
    reg(body, kTargetDpuRdma, 0x5034, 1);
    reg(body, kTargetDpuRdma, 0x5038, 0);
    reg(body, kTargetDpuRdma, 0x503c, 0);
    reg(body, kTargetDpuRdma, 0x5040, 0);
    reg(body, kTargetDpuRdma, 0x5044, 0x00004001);
    reg(body, kTargetDpuRdma, 0x5048, 0);
    reg(body, kTargetDpuRdma, 0x504c, 0);
    reg(body, kTargetDpuRdma, 0x5064, 0);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);

    reg(body, kTargetDpu, 0x4100, linear_only ? 0x00030000u : 0x00020000u);
    const auto& table = scaled
        ? (linear_only ? silu_lut_scaled::kLoTable : silu_lut_scaled::kLeTable)
        : (linear_only ? silu_lut::kLoTable : silu_lut::kLeTable);
    for (std::uint32_t value : table) {
        reg(body, kTargetDpu, 0x4104, value);
    }
    return task;
}

RawTask make_silu_output_converter(const Buffer& output,
                                   const Buffer& intermediate,
                                   std::uint32_t hout, std::uint32_t wout,
                                   std::uint32_t n,
                                   std::uint32_t pixels_aligned, bool full,
                                   const Buffer* residual = nullptr) {
    RawTask task;
    task.op_idx = 1;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(69);

    const std::uint32_t dst_addr =
        static_cast<std::uint32_t>(BufferAccess::dma_address(output));
    const std::uint32_t src_addr =
        static_cast<std::uint32_t>(BufferAccess::dma_address(intermediate));
    const std::uint32_t full_pixels = hout * wout;
    const std::uint32_t notch =
        (pixels_aligned - full_pixels) * 16u;
    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x54000002);
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, dst_addr);
    reg(body, kTargetDpu, 0x4024, 8u * pixels_aligned);
    reg(body, kTargetDpu, 0x4030, wout - 1u);
    reg(body, kTargetDpu, 0x4034, hout - 1u);
    reg(body, kTargetDpu, 0x4038, 0);
    reg(body, kTargetDpu, 0x403c, ((n - 1u) << 16) | (n - 1u));
    reg(body, kTargetDpu, 0x4040, 0x00000042);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0x22cd0000);
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, 2);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, 0x00000042);
    reg(body, kTargetDpu, 0x4064, 0);
    reg(body, kTargetDpu, 0x4068, 0x22cd0000);
    reg(body, kTargetDpu, 0x406c, 0);
    reg(body, kTargetDpu, 0x4070, 0x00000383);
    reg(body, kTargetDpu, 0x4074, 0);
    reg(body, kTargetDpu, 0x4078, 1);
    reg(body, kTargetDpu, 0x407c, 0);
    reg(body, kTargetDpu, 0x4080, 0);
    reg(body, kTargetDpu, 0x4084, 1);
    reg(body, kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }
    reg(body, kTargetDpu, 0x40c0, 8u * pixels_aligned);
    reg(body, kTargetDpu, 0x40c4, 0);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }

    reg(body, kTargetDpuRdma, 0x500c, wout - 1u);
    reg(body, kTargetDpuRdma, 0x5010, hout - 1u);
    reg(body, kTargetDpuRdma, 0x5014, n - 1u);
    reg(body, kTargetDpuRdma, 0x5018, src_addr);
    if (full) {
        reg(body, kTargetDpuRdma, 0x501c, 1);
        reg(body, kTargetDpuRdma, 0x5020, 0);
        reg(body, kTargetDpuRdma, 0x5024, 0);
        reg(body, kTargetDpuRdma, 0x5028, 1);
        reg(body, kTargetDpuRdma, 0x502c, 0);
        reg(body, kTargetDpuRdma, 0x5030, 0);
        reg(body, kTargetDpuRdma, 0x5034, 1);
        reg(body, kTargetDpuRdma, 0x5038, src_addr);
        reg(body, kTargetDpuRdma, 0x503c, 0);
        reg(body, kTargetDpuRdma, 0x5040, 0);
        reg(body, kTargetDpuRdma, 0x5044, 0x0002c041);
        reg(body, kTargetDpuRdma, 0x5048, 0);
        reg(body, kTargetDpuRdma, 0x504c, notch);
        reg(body, kTargetDpuRdma, 0x5064, 0);
        reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    } else {
        reg(body, kTargetDpuRdma, 0x5020, 0);
        reg(body, kTargetDpuRdma, 0x502c, 0);
        reg(body, kTargetDpuRdma, 0x5038, src_addr);
        reg(body, kTargetDpuRdma, 0x5044, 0x0002c041);
        reg(body, kTargetDpuRdma, 0x504c, notch);
    }
    if (residual != nullptr) {
        const std::uint32_t residual_addr =
            static_cast<std::uint32_t>(BufferAccess::dma_address(*residual));
        const std::uint32_t ew_surf_stride = 8u * pixels_aligned;
        // Enable the EW RDMA second operand (FP16 feature) and add it after
        // the FP32 LUT-domain scaling in the same DPU task.
        reg(body, kTargetDpu, 0x4070, 0x100002d0u);
        reg(body, kTargetDpuRdma, 0x5034, 0x40000004u);
        reg(body, kTargetDpuRdma, 0x5038, residual_addr);
        reg(body, kTargetDpuRdma, 0x503c, ew_surf_stride - 8u);
        reg(body, kTargetDpuRdma, 0x5040, ew_surf_stride);
    }
    return task;
}

struct ConvBand {
    std::uint32_t in_start = 0;
    std::uint32_t in_rows = 0;
    std::uint32_t out_start = 0;
    std::uint32_t out_rows = 0;
    std::uint32_t pad_top = 0;
};

RawTask build_conv_task(std::uint32_t w, std::uint32_t c, std::uint32_t n,
                        std::uint32_t kernel, std::uint32_t stride,
                        std::uint32_t pad_left, std::uint32_t full_h,
                        std::uint32_t input_surface_stride,
                        std::uint32_t wout, std::uint32_t pixels_aligned,
                        std::uint32_t input_addr, std::uint32_t weight_addr,
                        std::uint32_t output_addr, bool has_bias,
                        std::uint32_t bias_addr, std::uint32_t weight_bytes,
                        const ConvBand& band, std::uint32_t data_banks,
                        std::uint32_t weight_banks, bool weight_reuse,
                        bool depthwise, bool silu, bool compact_c3,
                        bool silu_fp16 = false,
                        std::uint32_t residual_band_addr = 0,
                        std::uint32_t residual_surf_stride = 0,
                        std::uint32_t residual_notch = 0) {
    const std::uint32_t logical_c = compact_c3 ? 3u : c;
    // FEATURE_GRAINS is limited by the rows fetched for this band:
    // min(Hin, stride + kernel + stride*floor(16/Wout)).
    const std::uint32_t grains = std::min<std::uint32_t>(
        band.in_rows, stride + kernel + stride * (16u / wout));
    if (grains > 1023) {
        throw Error(ErrorCode::Unsupported, "feature grain count exceeds its field");
    }
    const std::uint32_t channels_entries = w * c / 16u;
    const std::uint32_t pad_cfg = (pad_left << 4) | band.pad_top;
    const std::uint32_t weight_kernels = depthwise ? 1u : n;
    const std::uint32_t cbuf_cfg =
        (weight_banks << 4) | data_banks | (weight_reuse ? 0x2000u : 0u);

    RawTask task;
    task.op_idx = 1;
    task.enable_mask = has_bias ? 0x1f : 0x0f;
    task.int_mask = 0x300;
    task.op_enable = has_bias ? 0x1f : 0x0f;
    std::vector<Word>& body = task.body;
    body.reserve(has_bias ? 133 : 113);

    // Sub-unit wake-up and CNA setup.
    reg(body, kTargetCna, 0x1004, silu ? 0x00000030 : 0x0000000e);
    reg(body, kTargetCmac, 0x2004, silu ? 0x00000030 : 0x0000000e);
    reg(body, kTargetCore, 0x3004, silu ? 0x00000030 : 0x0000000e);
    reg(body, kTargetCna, 0x1040, cbuf_cfg);
    reg(body, kTargetDpu, 0x4004, silu ? 0x00000030 : 0x0000000e);
    if (has_bias) {
        reg(body, kTargetDpuRdma, 0x5004, silu ? 0x00000030 : 0x0000000e);
    }

    // FP16 precision on CNA.
    reg(body, kTargetCna, 0x100c,
        depthwise ? 0x00000223 : (compact_c3 ? 0x0000a220 : 0x00000220));
    reg(body, kTargetCna, 0x1010, grains << 4);
    reg(body, kTargetCna, 0x1014, (stride << 3) | stride);
    reg(body, kTargetCna, 0x1018,
        compact_c3 ? (band.in_rows * w * 9u) : 0u);
    reg(body, kTargetCna, 0x1020, (w << 16) | band.in_rows);
    reg(body, kTargetCna, 0x1024,
        ((logical_c - 1u) << 16) | c);
    reg(body, kTargetCna, 0x1028, wout);
    reg(body, kTargetCna, 0x102c, wout * band.out_rows);
    reg(body, kTargetCna, 0x1030, weight_bytes);
    reg(body, kTargetCna, 0x1034, c * kernel * kernel * 2u);
    reg(body, kTargetCna, 0x1038,
        (kernel << 24) | (kernel << 16) | weight_kernels);
    reg(body, kTargetCna, 0x1040, cbuf_cfg);
    if (compact_c3) {
        reg(body, kTargetCna, 0x1044,
            (align4(w) << 16) | ((w * c + 15u) / 16u));
    } else {
        reg(body, kTargetCna, 0x1044, (w << 16) | channels_entries);
    }
    reg(body, kTargetCna, 0x104c, 0x0000000a);
    reg(body, kTargetCna, 0x1050, 0x00010000);
    reg(body, kTargetCna, 0x1054, 0x00010000);
    reg(body, kTargetCna, 0x1058, 0x00010000);
    reg(body, kTargetCna, 0x105c, 0x00010000);
    reg(body, kTargetCna, 0x1060, 0);
    reg(body, kTargetCna, 0x1064, 0);
    reg(body, kTargetCna, 0x1068, pad_cfg);
    reg(body, kTargetCna, 0x1070, input_addr);
    reg(body, kTargetCna, 0x1074, 0);
    reg(body, kTargetCna, 0x1078, 0x00171c07);
    reg(body, kTargetCna, 0x107c, compact_c3 ? ((w * 3u + 3u) / 4u) : w);
    reg(body, kTargetCna, 0x1080, input_surface_stride);
    reg(body, kTargetCna, 0x1084,
        compact_c3 ? ((align4(w) << 16) | band.in_rows)
                   : ((w << 16) | band.in_rows));
    reg(body, kTargetCna, 0x1088, c);
    reg(body, kTargetCna, 0x1100, 0);
    reg(body, kTargetCna, 0x1104, 0);
    reg(body, kTargetCna, 0x1110, weight_addr);
    for (std::uint32_t offset = 0x1114; offset <= 0x114c; offset += 4) {
        reg(body, kTargetCna, offset, 0);
    }
    reg(body, kTargetCna, 0x1210, 0);
    for (std::uint32_t offset = 0x1214; offset <= 0x1230; offset += 4) {
        reg(body, kTargetCna, offset, 0);
    }

    // FP16 MAC / accumulator path.
    reg(body, kTargetCmac, 0x200c, depthwise ? 0x00002003 : 0x00002001);
    reg(body, kTargetCore, 0x300c, depthwise ? 0x00002002 : 0x00002000);
    reg(body, kTargetCore, 0x3010,
        ((band.out_rows - 1u) << 16) | (wout - 1u));
    reg(body, kTargetCore, 0x3014, n - 1u);
    reg(body, kTargetCore, 0x302c, 0);

    // FP16 accumulator input and the DPU output format. Regular SiLU first
    // writes an FP32 intermediate that a following DPU-only task converts to
    // FP16; scaled SiLU writes the scaled FP16 intermediate directly.
    reg(body, kTargetDpu, 0x400c, depthwise ? 0x00000138 : 0x00000108);
    reg(body, kTargetDpu, 0x4010,
        silu && !silu_fp16 ? 0xa8000002 : 0x48000002);
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, output_addr);
    reg(body, kTargetDpu, 0x4024,
        (silu && !silu_fp16 ? 16u : 8u) * pixels_aligned);
    reg(body, kTargetDpu, 0x4030, wout - 1u);
    reg(body, kTargetDpu, 0x4034, band.out_rows - 1u);
    reg(body, kTargetDpu, 0x4038, 0);
    reg(body, kTargetDpu, 0x403c, ((n - 1u) << 16) | (n - 1u));
    reg(body, kTargetDpu, 0x4040, has_bias ? 0x00000158 : 0x00000053);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0);
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, depthwise ? 0x0000036e : 0x00000126);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, silu ? 0x00000048 : 0x00000053);
    reg(body, kTargetDpu, 0x4064, silu ? 0x80000000 : 0);
    reg(body, kTargetDpu, 0x4068, silu ? 0x69840000 : 0);
    reg(body, kTargetDpu, 0x406c, 0);
    reg(body, kTargetDpu, 0x4070, silu ? 0x00000302 : 0x00000383);
    reg(body, kTargetDpu, 0x4074, 0);
    reg(body, kTargetDpu, 0x4078, 1);
    reg(body, kTargetDpu, 0x407c, 0);
    reg(body, kTargetDpu, 0x4080, 0);
    reg(body, kTargetDpu, 0x4084, 1);
    reg(body, kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }
    reg(body, kTargetDpu, 0x40c0,
        (silu && !silu_fp16 ? (depthwise ? 64u : 32u)
                            : (depthwise ? 32u : 16u)) *
            pixels_aligned);
    reg(body, kTargetDpu, 0x40c4, 0);
    for (std::uint32_t i = 0; i < 12; ++i) {
        reg(body, kTargetDpu, 0x4100 + i * 4u,
            silu ? kSiluLutConfig[i] : 0u);
    }
    if (has_bias) {
        // BS stream from the DPU_RDMA block. The bias is N FP32 values.
        reg(body, kTargetDpuRdma, 0x500c, wout - 1u);
        reg(body, kTargetDpuRdma, 0x5010, band.out_rows - 1u);
        reg(body, kTargetDpuRdma, 0x5014, n - 1u);
        reg(body, kTargetDpuRdma, 0x5018, 0);
        reg(body, kTargetDpuRdma, 0x501c, 0x00000002);
        reg(body, kTargetDpuRdma, 0x5020, bias_addr);
        reg(body, kTargetDpuRdma, 0x5024, n / 2u - 1u);
        reg(body, kTargetDpuRdma, 0x5028, 0x00000001);
        reg(body, kTargetDpuRdma, 0x502c, 0);
        reg(body, kTargetDpuRdma, 0x5030, 0);
        reg(body, kTargetDpuRdma, 0x5034, 0x00000001);
        reg(body, kTargetDpuRdma, 0x5038, 0);
        reg(body, kTargetDpuRdma, 0x503c, 0);
        reg(body, kTargetDpuRdma, 0x5040, 0);
        reg(body, kTargetDpuRdma, 0x5044,
            silu ? (depthwise ? 0x00014046 : 0x00014040)
                 : (depthwise ? 0x0002c046 : 0x0002c040));
        reg(body, kTargetDpuRdma, 0x5048, 0);
        reg(body, kTargetDpuRdma, 0x504c, 0);
        reg(body, kTargetDpuRdma, 0x5064, 0);
        reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    }
    if (residual_band_addr != 0) {
        // Add a same-shape FP16 residual Feature through the EW RDMA stage.
        // Only the no-SiLU conv path uses this; SiLU adds the residual in the
        // following FP32->FP16 converter task instead.
        reg(body, kTargetDpu, 0x4070, 0x100002d0u);
        reg(body, kTargetDpuRdma, 0x5034, 0x40000004u);
        reg(body, kTargetDpuRdma, 0x5038, residual_band_addr);
        reg(body, kTargetDpuRdma, 0x503c, residual_surf_stride - 8u);
        reg(body, kTargetDpuRdma, 0x5040, residual_surf_stride);
        reg(body, kTargetDpuRdma, 0x504c, residual_notch);
    }
    return task;
}


// DPU-only channel copy used by the low-channel dense-conv wrappers. It is
// the same copy shape as concat/split's channel copies: source planes are
// walked compactly with a plane notch, destination uses aligned plane bytes.
void append_copy_channels(Program& program, const Buffer& src,
                          std::uint64_t src_plane_bytes, const Buffer& dst,
                          std::uint32_t dst_plane_bytes, std::uint32_t h,
                          std::uint32_t w, std::uint32_t channels) {
    if (h == 0 || w == 0 || channels == 0 || channels % 4u != 0 ||
        channels > 8192) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv channel copy geometry is invalid");
    }
    const std::uint64_t compact_bytes =
        static_cast<std::uint64_t>(h) * w * 8u;
    if (src_plane_bytes < compact_bytes ||
        dst_plane_bytes != align4(static_cast<std::uint32_t>(
                               static_cast<std::uint64_t>(h) * w)) *
                               8u) {
        throw Error(ErrorCode::Unsupported,
                    "conv channel copy plane stride is unsupported");
    }
    const std::uint64_t src_bytes =
        static_cast<std::uint64_t>(channels / 4u) * src_plane_bytes;
    const std::uint64_t dst_bytes =
        static_cast<std::uint64_t>(channels / 4u) * dst_plane_bytes;
    auto check = [](const Buffer& buffer, std::uint64_t bytes,
                    const char* what) -> std::uint32_t {
        if (!buffer.valid() || buffer.size_bytes() < bytes) {
            throw Error(ErrorCode::InvalidArgument,
                        std::string("conv channel copy ") + what +
                            " buffer is too small");
        }
        const std::uint64_t base = BufferAccess::dma_address(buffer);
        if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
            bytes > (std::uint64_t{1} << 32) - base) {
            throw Error(ErrorCode::Unsupported,
                        std::string("conv channel copy ") + what +
                            " is outside the 32-bit address window");
        }
        if ((base & 15u) != 0) {
            throw Error(ErrorCode::Unsupported,
                        "conv channel copy buffers must be 16-byte aligned");
        }
        return static_cast<std::uint32_t>(base);
    };
    const std::uint32_t src_addr = check(src, src_bytes, "input");
    const std::uint32_t dst_addr = check(dst, dst_bytes, "output");
    const std::uint32_t input_notch = static_cast<std::uint32_t>(
        src_plane_bytes - compact_bytes);
    const std::uint32_t channel_field = channels - 1u;

    ProgramAccess::retain(program, src);
    ProgramAccess::retain(program, dst);
    RawTask task;
    task.op_idx = 1;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    std::vector<Word>& body = task.body;
    body.reserve(69);
    auto z = [&body](std::uint64_t target, std::uint32_t offset) {
        reg(body, target, offset, 0);
    };
    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x48000002);
    z(kTargetDpu, 0x4014);
    reg(body, kTargetDpu, 0x4020, dst_addr);
    reg(body, kTargetDpu, 0x4024, dst_plane_bytes);
    reg(body, kTargetDpu, 0x4030, w - 1u);
    reg(body, kTargetDpu, 0x4034, h - 1u);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c,
        channel_field | (channel_field << 16));
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    z(kTargetDpu, 0x4044);
    z(kTargetDpu, 0x4048);
    z(kTargetDpu, 0x404c);
    reg(body, kTargetDpu, 0x4050, 0x00000002);
    z(kTargetDpu, 0x4054);
    reg(body, kTargetDpu, 0x4060, 0x00000053);
    z(kTargetDpu, 0x4064);
    z(kTargetDpu, 0x4068);
    z(kTargetDpu, 0x406c);
    reg(body, kTargetDpu, 0x4070, 0x00000383);
    z(kTargetDpu, 0x4074);
    reg(body, kTargetDpu, 0x4078, 1);
    z(kTargetDpu, 0x407c);
    z(kTargetDpu, 0x4080);
    reg(body, kTargetDpu, 0x4084, 1);
    z(kTargetDpu, 0x4088);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        z(kTargetDpu, offset);
    }
    reg(body, kTargetDpu, 0x40c0, dst_plane_bytes);
    z(kTargetDpu, 0x40c4);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        z(kTargetDpu, offset);
    }
    reg(body, kTargetDpuRdma, 0x500c, w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, channel_field);
    reg(body, kTargetDpuRdma, 0x5018, src_addr);
    reg(body, kTargetDpuRdma, 0x501c, 1);
    z(kTargetDpuRdma, 0x5020);
    z(kTargetDpuRdma, 0x5024);
    reg(body, kTargetDpuRdma, 0x5028, 1);
    z(kTargetDpuRdma, 0x502c);
    z(kTargetDpuRdma, 0x5030);
    reg(body, kTargetDpuRdma, 0x5034, 1);
    z(kTargetDpuRdma, 0x5038);
    z(kTargetDpuRdma, 0x503c);
    z(kTargetDpuRdma, 0x5040);
    reg(body, kTargetDpuRdma, 0x5044, 0x00014041);
    z(kTargetDpuRdma, 0x5048);
    reg(body, kTargetDpuRdma, 0x504c, input_notch);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    ProgramAccess::append(program, std::move(task));
}

void encode_conv_impl(Program& program, const Buffer& input,
                      const Buffer& native_weight, const Buffer& output,
                      uint32_t h, uint32_t w, uint32_t c, uint32_t n,
                      uint32_t kernel, uint32_t stride, uint32_t pad_top,
                      uint32_t pad_bottom, uint32_t pad_left,
                      uint32_t pad_right, bool depthwise,
                      const Buffer* bias, bool silu,
                      FeatureLayout input_layout, bool compact_c3,
                      const Buffer* residual = nullptr, bool silu_scaled = false,
                      bool silu_scaled_keep = false) {
    if (h == 0 || w == 0 || c == 0 || n == 0 || kernel == 0 || stride == 0) {
        throw Error(ErrorCode::InvalidArgument, "convolution geometry must be non-zero");
    }
    if (compact_c3) {
        if (c != 3) {
            throw Error(ErrorCode::InvalidArgument,
                        "compact C=3 convolution requires cin == 3");
        }
        if (depthwise) {
            throw Error(ErrorCode::Unsupported,
                        "compact C=3 convolution does not support depthwise");
        }
        c = 4u;
    } else if (c < 16 || c % 16 != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 convolution currently requires C % 16 == 0");
    }
    if (n < 8 || n % 8 != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 convolution currently requires N % 8 == 0");
    }
    if (depthwise && n != c) {
        throw Error(ErrorCode::InvalidArgument,
                    "depthwise convolution requires output channels == input channels");
    }
    if (kernel > 7) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 convolution currently supports kernel <= 7");
    }
    if (h > 1022 || w > 2047 || pad_top > 15 || pad_left > 15 ||
        pad_bottom > 15 || pad_right > 15) {
        throw Error(ErrorCode::Unsupported,
                    "convolution exceeds the current CNA geometry fields");
    }
    if (h + pad_top + pad_bottom < kernel || w + pad_left + pad_right < kernel) {
        throw Error(ErrorCode::InvalidArgument,
                    "convolution kernel is larger than the padded input");
    }
    const std::uint32_t hout = (h + pad_top + pad_bottom - kernel) / stride + 1;
    const std::uint32_t wout = (w + pad_left + pad_right - kernel) / stride + 1;

    if (input_layout != FeatureLayout::Compact &&
        input_layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    if (residual != nullptr && !silu && bias == nullptr) {
        throw Error(ErrorCode::Unsupported,
                    "convolution residual add without SiLU requires bias");
    }
    if (silu_scaled) {
        if (!silu) {
            throw Error(ErrorCode::InvalidArgument,
                        "scaled SiLU convolution requires SiLU activation");
        }
        if (residual != nullptr) {
            throw Error(ErrorCode::Unsupported,
                        "scaled SiLU convolution does not support residual Add");
        }
        const std::uint32_t hout = (h + pad_top + pad_bottom - kernel) / stride + 1;
        const std::uint32_t wout = (w + pad_left + pad_right - kernel) / stride + 1;
        if (n % 16u != 0 || n > 8192u || hout > 8192u || wout > 8192u) {
            throw Error(ErrorCode::Unsupported,
                        "scaled SiLU convolution requires N%16==0 and N/H/W <= 8192");
        }
    }
    if (silu_scaled_keep && !silu_scaled) {
        throw Error(ErrorCode::InvalidArgument,
                    "silu_scaled_keep requires silu_scaled=true");
    }
    const std::uint32_t input_plane_pixels = input_layout == FeatureLayout::Aligned
        ? align4(h * w)
        : h * w;
    const std::uint32_t compact_row_elements = ((3u * w + 3u) / 4u) * 4u;
    const std::uint64_t compact_row_bytes =
        static_cast<std::uint64_t>(compact_row_elements) * 2u;
    const std::uint64_t input_storage_bytes = compact_c3
        ? checked_bytes(static_cast<std::uint64_t>(h) * compact_row_elements, 2,
                        "compact input tensor")
        : checked_bytes(static_cast<std::uint64_t>(c / 4u) * input_plane_pixels * 4u,
                        2, "input tensor");
    // Compact C=3 is expanded to a C=4 (padded) row in CBUF: W*4*2 bytes per
    // row even though the source row is stored as ceil(3W/4) 4-lane groups.
    const std::uint64_t input_bytes = compact_c3
        ? checked_bytes(static_cast<std::uint64_t>(h) * w * c, 2,
                        "compact input tensor")
        : input_storage_bytes;
    const std::uint64_t weight_elements =
        depthwise ? static_cast<std::uint64_t>(c) * kernel * kernel
                  : static_cast<std::uint64_t>(n) * c * kernel * kernel;
    const std::uint64_t weight_bytes =
        checked_bytes(weight_elements, 2, "weight tensor");
    const std::uint32_t pixels_aligned = align4(hout * wout);
    const std::uint64_t output_bytes = checked_bytes(
        static_cast<std::uint64_t>(n / 4) * pixels_aligned * 4, 2,
        "output tensor");
    const bool silu_fp16 = silu_scaled;
    const bool silu_keep = silu_scaled && silu_scaled_keep;
    const std::uint64_t intermediate_bytes = silu
        ? checked_bytes(static_cast<std::uint64_t>(n / 4) * pixels_aligned * 4,
                        silu_fp16 ? 2u : 4u, "SiLU intermediate tensor")
        : 0;
    if (input.size_bytes() < input_storage_bytes ||
        native_weight.size_bytes() < weight_bytes ||
        output.size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 convolution buffer is smaller than the logical tensor");
    }

    Buffer intermediate;
    std::uint64_t intermediate_addr = 0;
    if (silu && !silu_keep) {
        intermediate = DeviceAccess::allocate(
            ProgramAccess::state(program).device, intermediate_bytes, 0);
        intermediate_addr = BufferAccess::dma_address(intermediate);
    }
    const std::uint64_t a_addr = BufferAccess::dma_address(input);
    const std::uint64_t b_addr = BufferAccess::dma_address(native_weight);
    const std::uint64_t output_addr = BufferAccess::dma_address(output);
    std::uint64_t bias_addr = 0;
    std::uint64_t bias_bytes = 0;
    if (bias != nullptr) {
        bias_bytes = checked_bytes(static_cast<std::uint64_t>(n), 4, "bias tensor");
        if (!bias->valid() || bias->size_bytes() < bias_bytes) {
            throw Error(ErrorCode::InvalidArgument,
                        "FP16 convolution bias buffer is invalid or too small");
        }
        bias_addr = BufferAccess::dma_address(*bias);
    }
    auto check_range = [](std::uint64_t base, std::uint64_t bytes,
                          const char* what) {
        if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
            bytes > (std::uint64_t{1} << 32) - base) {
            throw Error(ErrorCode::Unsupported,
                        std::string("FP16 convolution ") + what +
                            " is outside the 32-bit address window");
        }
    };
    check_range(a_addr, input_storage_bytes, "input");
    check_range(b_addr, weight_bytes, "weight");
    check_range(output_addr, output_bytes, "output");
    if (silu && !silu_keep) {
        check_range(intermediate_addr, intermediate_bytes, "SiLU intermediate");
    }
    if (bias != nullptr) {
        check_range(bias_addr, bias_bytes, "bias");
    }

    // Weight banks are a streaming buffer; only the feature band must fit the
    // data banks. When the whole feature fits, use just the needed data banks
    // and give the rest to weight streaming (as the vendor does). When tiling
    // is required, use the maximum 7 data banks and 1 streaming bank.
    const bool needs_spatial_tiling =
        input_bytes > static_cast<std::uint64_t>(kCbufBanks - 1) * kCbufBankBytes;
    std::uint32_t data_banks = needs_spatial_tiling
        ? static_cast<std::uint32_t>(kCbufBanks - 1)
        : std::max<std::uint32_t>(1, ceil_div(input_bytes, kCbufBankBytes));
    // Weight streaming keeps one output-channel group (or depthwise channel
    // group) resident at a time. That group must fit the weight banks: a 7/1
    // split only works when the whole weight block fits the single weight bank,
    // and a 2-bank window cannot hold a C=512/K=3 8-output-channel block
    // (8 * 512 * 9 * 2 = 73728 B > 64 KiB), which hangs the RK3566 CNA. Reserve
    // enough weight banks for the streaming block and let the feature rows split
    // into one more band instead. This covers C=256/K=3 and C=512/K=3 YOLO convs.
    const std::uint64_t stream_block_bytes =
        depthwise
            ? std::min<std::uint64_t>(
                  weight_bytes, static_cast<std::uint64_t>(16u) * kernel * kernel * 2u)
            : std::min<std::uint64_t>(
                  weight_bytes, static_cast<std::uint64_t>(8u) * c * kernel * kernel * 2u);
    std::uint32_t weight_banks = kCbufBanks - data_banks;
    if (weight_bytes > static_cast<std::uint64_t>(weight_banks) * kCbufBankBytes) {
        const std::uint64_t block_banks =
            (stream_block_bytes + kCbufBankBytes - 1u) / kCbufBankBytes;
        // Streaming needs a second bank for the ping-pong loader even when one
        // output-channel group's weights fit in a single bank; a 7/1 split
        // produces wrong results (k1/k3) instead of merely being slower.
        const std::uint64_t needed = std::max<std::uint64_t>(2u, block_banks);
        if (needed >= kCbufBanks) {
            throw Error(ErrorCode::Unsupported,
                        "weight streaming block does not fit the CBUF banks");
        }
        if (weight_banks < needed)
            data_banks = static_cast<std::uint32_t>(kCbufBanks - needed);
    }
    if (data_banks == 0 || data_banks >= kCbufBanks) {
        throw Error(ErrorCode::Unsupported, "convolution CBUF bank split is invalid");
    }
    weight_banks = kCbufBanks - data_banks;
    const bool weight_can_reuse =
        weight_bytes <= static_cast<std::uint64_t>(weight_banks) * kCbufBankBytes;

    const std::uint64_t row_bytes = static_cast<std::uint64_t>(w) * c * 2;
    const std::uint64_t capacity =
        static_cast<std::uint64_t>(data_banks) * kCbufBankBytes;
    if (row_bytes > capacity) {
        throw Error(ErrorCode::Unsupported,
                    "one input row does not fit the feature CBUF banks");
    }
    const std::uint64_t max_input_rows = capacity / row_bytes;

    std::vector<ConvBand> bands;
    std::uint32_t oy = 0;
    while (oy < hout) {
        const std::uint64_t oy_stride = static_cast<std::uint64_t>(oy) * stride;
        const std::uint32_t in_start = oy_stride > pad_top
            ? static_cast<std::uint32_t>(oy_stride - pad_top)
            : 0;
        std::uint32_t best_out = 0;
        std::uint32_t best_in = 0;
        for (std::uint32_t cand = 1; oy + cand <= hout; ++cand) {
            const std::int64_t last = static_cast<std::int64_t>(oy + cand - 1) *
                                          stride +
                                      static_cast<std::int64_t>(kernel - 1) -
                                      static_cast<std::int64_t>(pad_top);
            if (last < 0) {
                break;
            }
            const std::uint64_t in_end = std::min<std::uint64_t>(
                h - 1, static_cast<std::uint64_t>(last));
            if (in_end < in_start) {
                break;
            }
            const std::uint64_t rows = in_end - in_start + 1;
            if (rows > max_input_rows) {
                break;
            }
            best_out = cand;
            best_in = static_cast<std::uint32_t>(rows);
        }
        if (best_out == 0) {
            throw Error(ErrorCode::Unsupported,
                        "a single output band does not fit the feature CBUF banks");
        }
        ConvBand band;
        band.in_start = in_start;
        band.in_rows = best_in;
        band.out_start = oy;
        band.out_rows = best_out;
        band.pad_top = oy_stride < pad_top
            ? static_cast<std::uint32_t>(pad_top - oy_stride)
            : 0;
        bands.push_back(band);
        oy += best_out;
    }

    std::uint64_t residual_base = 0;
    const std::uint32_t residual_surf_stride = 8u * pixels_aligned;
    if (residual != nullptr) {
        if (silu && pixels_aligned != hout * wout) {
            throw Error(ErrorCode::Unsupported,
                        "SiLU convolution residual add requires H*W to be a multiple of 4");
        }
        const std::uint64_t output_bytes2 =
            static_cast<std::uint64_t>(n / 4u) * pixels_aligned * 4u * 2u;
        if (!residual->valid() || residual->size_bytes() < output_bytes2) {
            throw Error(ErrorCode::InvalidArgument,
                        "convolution residual buffer is too small");
        }
        residual_base = BufferAccess::dma_address(*residual);
        if (residual_base == 0 ||
            residual_base > std::numeric_limits<std::uint32_t>::max() ||
            output_bytes2 > (std::uint64_t{1} << 32) - residual_base) {
            throw Error(ErrorCode::Unsupported,
                        "convolution residual is outside the 32-bit address window");
        }
        ProgramAccess::retain(program, *residual);
    }
    const std::uint64_t conv_output_base =
        (silu && !silu_keep) ? intermediate_addr : output_addr;
    const std::uint32_t conv_output_element =
        silu ? (silu_fp16 ? 2u : 4u) : 2u;
    std::vector<RawTask> conv_tasks;
    conv_tasks.reserve(bands.size());
    for (std::size_t i = 0; i < bands.size(); ++i) {
        const ConvBand& band = bands[i];
        const std::uint64_t in_ptr = compact_c3
            ? a_addr + static_cast<std::uint64_t>(band.in_start) * compact_row_bytes
            : a_addr + static_cast<std::uint64_t>(band.in_start) * w * 4 * 2;
        const std::uint64_t out_ptr =
            conv_output_base +
            static_cast<std::uint64_t>(band.out_start) * wout * 4 *
                conv_output_element;
        if (in_ptr > std::numeric_limits<std::uint32_t>::max() ||
            out_ptr > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "band buffer pointer is outside the 32-bit address window");
        }
        const bool weight_reuse = i > 0 && weight_can_reuse;
        const std::uint32_t residual_band_addr =
            (!silu && residual != nullptr)
                ? static_cast<std::uint32_t>(
                      residual_base +
                      static_cast<std::uint64_t>(band.out_start) * wout * 8u)
                : 0u;
        const std::uint32_t residual_notch =
            (!silu && residual != nullptr)
                ? (pixels_aligned - band.out_rows * wout) * 8u
                : 0u;
        conv_tasks.push_back(build_conv_task(
            w, c, n, kernel, stride, pad_left, h,
            compact_c3 ? (h * w) : input_plane_pixels, wout, pixels_aligned,
            static_cast<std::uint32_t>(in_ptr),
            static_cast<std::uint32_t>(b_addr),
            static_cast<std::uint32_t>(out_ptr), bias != nullptr,
            static_cast<std::uint32_t>(bias_addr),
            static_cast<std::uint32_t>(weight_bytes), band, data_banks,
            weight_banks, weight_reuse, depthwise, silu, compact_c3,
            silu_fp16, residual_band_addr, residual_surf_stride, residual_notch));
    }

    if (silu) {
        const std::uint32_t lut_dummy_addr = static_cast<std::uint32_t>(
            silu_keep ? output_addr : intermediate_addr);
        RawTask load_le = make_silu_lut_loader(false, lut_dummy_addr, silu_fp16);
        RawTask load_lo = make_silu_lut_loader(true, lut_dummy_addr, silu_fp16);
        RawTask convert;
        if (!silu_fp16) {
            convert = make_silu_output_converter(
                output, intermediate, hout, wout, n, pixels_aligned,
                bias != nullptr, residual);
        }
        ProgramAccess::retain(program, input);
        ProgramAccess::retain(program, native_weight);
        ProgramAccess::retain(program, output);
        if (!silu_keep) ProgramAccess::retain(program, intermediate);
        if (bias != nullptr) {
            ProgramAccess::retain(program, *bias);
        }
        // The vendor uses a PC-only job for its LUT/fused graph. Pairing this
        // with the 0x30 S_POINTER values above is what the reference stream
        // does for the conv that hosts the LUT.
        ProgramAccess::state(program).job_flags = kJobPc;
        ProgramAccess::append(program, std::move(load_le));
        ProgramAccess::append(program, std::move(load_lo));
        for (RawTask& task : conv_tasks) {
            ProgramAccess::append(program, std::move(task));
        }
        if (silu_fp16 && !silu_scaled_keep) {
            Buffer scale_vector = DeviceAccess::allocate(
                ProgramAccess::state(program).device,
                static_cast<std::size_t>(n) * 2u, 0);
            std::vector<std::uint16_t> scale_host(
                static_cast<std::size_t>(n), 0x1c00u);
            scale_vector.write(scale_host.data(), scale_host.size() * 2u);
            ElementwiseJob restore;
            restore.input_a = &intermediate;
            restore.input_b = &scale_vector;
            restore.output = &output;
            restore.h = hout;
            restore.w = wout;
            restore.c = n;
            restore.op = ElementwiseOp::Mul;
            restore.broadcast_b = true;
            encode_elementwise(program, restore);
        } else if (!silu_fp16) {
            ProgramAccess::append(program, std::move(convert));
        }
    } else {
        ProgramAccess::retain(program, input);
        ProgramAccess::retain(program, native_weight);
        ProgramAccess::retain(program, output);
        if (bias != nullptr) {
            ProgramAccess::retain(program, *bias);
        }
        for (RawTask& task : conv_tasks) {
            ProgramAccess::append(program, std::move(task));
        }
    }
}

}  // namespace

void encode_conv2d(Program& program, const Conv2dJob& job) {
    if (job.input == nullptr || job.weight == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "convolution input, weight and output buffers are required");
    }
    if (job.input_offset != 0.0f) {
        throw Error(ErrorCode::Unsupported,
                    "RK3566 convolution input offset padding is not implemented");
    }
    const bool pad_cin = job.cin == 8u;
    const bool pad_cout = job.cout == 4u;
    if (pad_cout && job.residual != nullptr) {
        throw Error(ErrorCode::Unsupported,
                    "low-channel padded-output convolution residual add is not supported");
    }
    const bool recognized =
        (job.cin == 8u || job.cin % 16u == 0) &&
        (job.cout == 4u || job.cout % 8u == 0);
    if (job.depthwise || job.compact_c3 || !recognized ||
        (!pad_cin && !pad_cout)) {
        encode_conv_impl(program, *job.input, *job.weight, *job.output, job.h,
                         job.w, job.cin, job.cout, job.kernel, job.stride,
                         job.pad_top, job.pad_bottom, job.pad_left,
                         job.pad_right, job.depthwise, job.bias,
                         job.activation == Activation::SiLU, job.input_layout,
                         job.compact_c3, job.residual, job.silu_scaled,
                         job.silu_scaled_keep);
        return;
    }
    if (job.kernel == 0 || job.stride == 0 || job.h == 0 || job.w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "convolution geometry must be non-zero");
    }
    if (job.input_layout != FeatureLayout::Compact &&
        job.input_layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown feature layout");
    }
    const std::uint64_t padded_h =
        static_cast<std::uint64_t>(job.h) + job.pad_top + job.pad_bottom;
    const std::uint64_t padded_w =
        static_cast<std::uint64_t>(job.w) + job.pad_left + job.pad_right;
    if (padded_h < job.kernel || padded_w < job.kernel) {
        throw Error(ErrorCode::InvalidArgument,
                    "convolution kernel is larger than the padded input");
    }
    const std::uint64_t hout64 =
        (padded_h - job.kernel) / job.stride + 1u;
    const std::uint64_t wout64 =
        (padded_w - job.kernel) / job.stride + 1u;
    if (hout64 > std::numeric_limits<std::uint32_t>::max() ||
        wout64 > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "convolution output dimensions are out of range");
    }
    const std::uint32_t hout = static_cast<std::uint32_t>(hout64);
    const std::uint32_t wout = static_cast<std::uint32_t>(wout64);
    const std::uint32_t input_plane_pixels = job.input_layout == FeatureLayout::Aligned
        ? align4(static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(job.h) * job.w))
        : job.h * job.w;
    const std::uint64_t input_bytes =
        static_cast<std::uint64_t>(job.cin) * input_plane_pixels * 2u;
    const std::uint32_t output_plane_pixels = align4(
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(hout) * wout));
    const std::uint64_t output_bytes =
        static_cast<std::uint64_t>(job.cout) * output_plane_pixels * 2u;
    if (job.input->size_bytes() < input_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 convolution input buffer is smaller than the logical tensor");
    }
    if (job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 convolution output buffer is smaller than the logical tensor");
    }

    const auto& device = ProgramAccess::state(program).device;
    const std::uint32_t cpad = pad_cin ? 16u : job.cin;
    const std::uint32_t npad = pad_cout ? 8u : job.cout;
    Buffer padded_input;
    Buffer padded_output;
    Buffer padded_bias;
    const Buffer* inner_input = job.input;
    const Buffer* inner_output = job.output;
    const Buffer* inner_bias = job.bias;
    FeatureLayout inner_layout = job.input_layout;

    if (pad_cin) {
        const std::uint64_t bytes = feature_storage_bytes(16u, job.h, job.w,
                                                          FeatureLayout::Aligned);
        padded_input = DeviceAccess::allocate(device, static_cast<std::size_t>(bytes), 0);
        ProgramAccess::retain(program, padded_input);
        const std::uint64_t src_plane_bytes =
            static_cast<std::uint64_t>(input_plane_pixels) * 8u;
        append_copy_channels(program, *job.input, src_plane_bytes,
                             padded_input,
                             align4(static_cast<std::uint32_t>(
                                 static_cast<std::uint64_t>(job.h) * job.w)) *
                                 8u,
                             job.h, job.w, 8u);
        inner_input = &padded_input;
        inner_layout = FeatureLayout::Aligned;
        ProgramAccess::retain(program, *job.input);
    }
    if (pad_cout) {
        const std::uint64_t bytes = feature_storage_bytes(8u, hout, wout,
                                                          FeatureLayout::Aligned);
        padded_output = DeviceAccess::allocate(device, static_cast<std::size_t>(bytes), 0);
        ProgramAccess::retain(program, padded_output);
        inner_output = &padded_output;
        ProgramAccess::retain(program, *job.output);
        if (job.bias != nullptr) {
            if (!job.bias->valid() || job.bias->size_bytes() < 4u * 4u) {
                throw Error(ErrorCode::InvalidArgument,
                            "convolution bias buffer is smaller than N floats");
            }
            std::vector<float> host_bias(4u, 0.0f);
            job.bias->read(host_bias.data(), host_bias.size() * sizeof(float));
            std::vector<float> padded(8u, 0.0f);
            for (std::uint32_t i = 0; i < 4u; ++i) padded[i] = host_bias[i];
            padded_bias = DeviceAccess::allocate(device, 8u * sizeof(float), 0);
            padded_bias.write(padded.data(), padded.size() * sizeof(float));
            ProgramAccess::retain(program, padded_bias);
            inner_bias = &padded_bias;
        }
    }

    encode_conv_impl(program, *inner_input, *job.weight, *inner_output, job.h,
                     job.w, cpad, npad, job.kernel, job.stride, job.pad_top,
                     job.pad_bottom, job.pad_left, job.pad_right, false,
                     inner_bias, job.activation == Activation::SiLU,
                     inner_layout, false, job.residual, job.silu_scaled,
                     job.silu_scaled_keep);

    if (pad_cout) {
        const std::uint32_t plane_bytes =
            align4(static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(hout) * wout)) * 8u;
        append_copy_channels(program, padded_output, plane_bytes, *job.output,
                             plane_bytes, hout, wout, 4u);
        ProgramAccess::retain(program, *job.output);
    }
}

}  // namespace rknpu::arch::rk356x
