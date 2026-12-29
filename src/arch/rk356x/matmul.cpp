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

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

void reg(std::vector<Word>& body, std::uint64_t target, std::uint32_t offset,
         std::uint32_t value) {
    body.push_back(encode_register(target, offset, value));
}

std::uint64_t required_bytes(std::uint64_t elements, std::uint64_t element_size) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / element_size) {
        throw Error(ErrorCode::InvalidArgument, "tensor size overflows");
    }
    return elements * element_size;
}

void encode_1x1_impl(Program& program, const Buffer& input,
                     const Buffer& native_weight, const Buffer& output,
                     uint32_t data_w, uint32_t data_h, uint32_t out_w,
                     uint32_t out_h, uint32_t c, uint32_t n, uint32_t grains,
                     uint32_t line_stride, uint32_t surface_stride,
                     uint32_t dpu_dst_stride, uint32_t dpu_surface_add,
                     uint32_t dpu_notch, bool a_native,
                     uint32_t a_storage_stride, std::uint64_t a_offset_bytes,
                     std::uint64_t a_check_bytes, std::uint32_t data_banks,
                     std::uint32_t weight_banks) {
    const std::uint64_t b_bytes = required_bytes(static_cast<std::uint64_t>(c) * n, 2);
    // MatMul always writes FP16 Feature [C=N,H=out_w*out_h,W=1].
    const std::uint64_t c_bytes = required_bytes(
        static_cast<std::uint64_t>(n / 4u) * align4(out_w * out_h) * 4u, 2);
    if (input.size_bytes() < a_check_bytes || native_weight.size_bytes() < b_bytes ||
        output.size_bytes() < c_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 MatMul buffer is smaller than the logical tensor");
    }

    const std::uint64_t a_base = BufferAccess::dma_address(input);
    const std::uint64_t b_addr = BufferAccess::dma_address(native_weight);
    const std::uint64_t c_addr = BufferAccess::dma_address(output);
    if (a_base == 0 || b_addr == 0 || c_addr == 0 ||
        a_base + a_check_bytes > (std::uint64_t{1} << 32) ||
        a_offset_bytes > a_check_bytes) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul buffer is outside the 32-bit address window");
    }
    const std::uint64_t a_addr = a_base + a_offset_bytes;
    for (std::uint64_t address : {a_addr, b_addr, c_addr}) {
        if (address == 0 || address > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "FP16 MatMul buffer is outside the 32-bit address window");
        }
    }

    RawTask task;
    task.op_idx = 0;
    task.enable_mask = 0x0f;
    task.int_mask = 0x300;
    task.op_enable = 0x0f;
    std::vector<Word>& body = task.body;
    body.reserve(113);

    // Sub-unit wake-up and CNA setup, in the order used by the vendor stream.
    reg(body, kTargetCna, 0x1004, 0x0000000e);
    reg(body, kTargetCmac, 0x2004, 0x0000000e);
    reg(body, kTargetCore, 0x3004, 0x0000000e);
    reg(body, kTargetCna, 0x1040,
        (weight_banks << 4) | data_banks);
    reg(body, kTargetDpu, 0x4004, 0x0000000e);

    // FP16 input and FP16 processing on CNA.
    reg(body, kTargetCna, 0x100c, 0x00000220);
    reg(body, kTargetCna, 0x1010, (grains << 4));
    reg(body, kTargetCna, 0x1014, 0x00000009);  // unit strides
    reg(body, kTargetCna, 0x1018, 0x00000000);
    reg(body, kTargetCna, 0x1020, (data_w << 16) | data_h);
    reg(body, kTargetCna, 0x1024, ((c - 1u) << 16) | c);
    // These are A-input geometry fields (W and W*H). They coincide with
    // the C output geometry in both vendor layouts, but mixed A/C layouts
    // prove they belong to the input side.
    reg(body, kTargetCna, 0x1028, data_w);
    reg(body, kTargetCna, 0x102c, data_w * data_h);
    reg(body, kTargetCna, 0x1030, c * n * 2u);
    reg(body, kTargetCna, 0x1034, c * 2u);
    reg(body, kTargetCna, 0x1038, (1u << 24) | (1u << 16) | n);
    reg(body, kTargetCna, 0x1040,
        (weight_banks << 4) | data_banks);
    reg(body, kTargetCna, 0x1044, (data_w << 16) | (data_w * c / 16u));
    reg(body, kTargetCna, 0x104c, 0x0000000a);
    reg(body, kTargetCna, 0x1050, 0x00010000);
    reg(body, kTargetCna, 0x1054, 0x00010000);
    reg(body, kTargetCna, 0x1058, 0x00010000);
    reg(body, kTargetCna, 0x105c, 0x00010000);
    reg(body, kTargetCna, 0x1060, 0);
    reg(body, kTargetCna, 0x1064, 0);
    reg(body, kTargetCna, 0x1068, 0);
    reg(body, kTargetCna, 0x1070, static_cast<std::uint32_t>(a_addr));
    reg(body, kTargetCna, 0x1074, 0);
    reg(body, kTargetCna, 0x1078, 0x00171c07);
    reg(body, kTargetCna, 0x107c, line_stride);
    reg(body, kTargetCna, 0x1080, surface_stride);
    reg(body, kTargetCna, 0x1084, (data_w << 16) | data_h);
    reg(body, kTargetCna, 0x1088, c);
    reg(body, kTargetCna, 0x1100, 0);
    reg(body, kTargetCna, 0x1104, 0);
    reg(body, kTargetCna, 0x1110, static_cast<std::uint32_t>(b_addr));
    for (std::uint32_t offset = 0x1114; offset <= 0x114c; offset += 4) {
        reg(body, kTargetCna, offset, 0);
    }
    reg(body, kTargetCna, 0x1210, 0);
    for (std::uint32_t offset = 0x1214; offset <= 0x1230; offset += 4) {
        reg(body, kTargetCna, offset, 0);
    }

    // FP16 MAC/accumulator path.
    reg(body, kTargetCmac, 0x200c, 0x00002001);
    reg(body, kTargetCore, 0x300c, 0x00002000);
    reg(body, kTargetCore, 0x3010, ((out_h - 1u) << 16) | (out_w - 1u));
    reg(body, kTargetCore, 0x3014, n - 1u);
    reg(body, kTargetCore, 0x302c, 0);

    // FP16 accumulator input; the output format and write-out geometry are
    // supplied by the verified path (matrix or planar convolution).
    reg(body, kTargetDpu, 0x400c, 0x00000108);
    reg(body, kTargetDpu, 0x4010, 0x48000002);  // FP16 feature output
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, static_cast<std::uint32_t>(c_addr));
    reg(body, kTargetDpu, 0x4024, dpu_dst_stride);
    reg(body, kTargetDpu, 0x4030, out_w - 1u);
    reg(body, kTargetDpu, 0x4034, out_h - 1u);
    reg(body, kTargetDpu, 0x4038, dpu_notch);
    reg(body, kTargetDpu, 0x403c, ((n - 1u) << 16) | (n - 1u));
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0);
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, 0x00000126);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, 0x00000053);
    reg(body, kTargetDpu, 0x4064, 0);
    reg(body, kTargetDpu, 0x4068, 0);
    reg(body, kTargetDpu, 0x406c, 0);
    reg(body, kTargetDpu, 0x4070, 0x00000383);
    reg(body, kTargetDpu, 0x4074, 0);
    reg(body, kTargetDpu, 0x4078, 0x00000001);
    reg(body, kTargetDpu, 0x407c, 0);
    reg(body, kTargetDpu, 0x4080, 0);
    reg(body, kTargetDpu, 0x4084, 0x00000001);
    reg(body, kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }
    reg(body, kTargetDpu, 0x40c0, dpu_surface_add);
    reg(body, kTargetDpu, 0x40c4, 0);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }

    ProgramAccess::retain(program, input);
    ProgramAccess::retain(program, native_weight);
    ProgramAccess::retain(program, output);
    ProgramAccess::append(program, std::move(task));
}

void append_row_copy(Program& program, const Buffer& src, const Buffer& dst,
                     std::uint32_t rows, std::uint32_t cols, std::uint32_t channels,
                     std::uint32_t src_plane_bytes,
                     std::uint32_t dst_plane_bytes,
                     std::uint64_t dst_offset_bytes) {
    if (rows == 0 || cols == 0 || channels == 0 || channels % 4u != 0 ||
        src_plane_bytes < rows * cols * 8u || dst_plane_bytes == 0) {
        throw Error(ErrorCode::InvalidArgument, "MatMul row copy geometry is invalid");
    }
    const std::uint64_t src_addr = BufferAccess::dma_address(src);
    const std::uint64_t dst_base = BufferAccess::dma_address(dst);
    if (src_addr == 0 || dst_base == 0 ||
        src_addr > std::numeric_limits<std::uint32_t>::max() ||
        dst_base > std::numeric_limits<std::uint32_t>::max() ||
        dst_offset_bytes > std::numeric_limits<std::uint32_t>::max() -
                               dst_base) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul row copy buffer is outside the 32-bit window");
    }
    const std::uint32_t dst_addr =
        static_cast<std::uint32_t>(dst_base + dst_offset_bytes);
    const std::uint32_t input_notch = src_plane_bytes - rows * cols * 8u;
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
    reg(body, kTargetDpu, 0x4030, cols - 1u);
    reg(body, kTargetDpu, 0x4034, rows - 1u);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c, ((channels - 1u) << 16) | (channels - 1u));
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    z(kTargetDpu, 0x4044);
    z(kTargetDpu, 0x4048);
    z(kTargetDpu, 0x404c);
    reg(body, kTargetDpu, 0x4050, 2);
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
    reg(body, kTargetDpuRdma, 0x500c, cols - 1u);
    reg(body, kTargetDpuRdma, 0x5010, rows - 1u);
    reg(body, kTargetDpuRdma, 0x5014, channels - 1u);
    reg(body, kTargetDpuRdma, 0x5018, static_cast<std::uint32_t>(src_addr));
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

}  // namespace

void encode_matmul(Program& program, const MatMulJob& job) {
    if (job.input == nullptr || job.weight == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "matmul input, weight and output buffers are required");
    }
    const Buffer& input = *job.input;
    const Buffer& native_weight = *job.weight;
    const Buffer& output = *job.output;
    const uint32_t m = job.m;
    const uint32_t k = job.k;
    const uint32_t n = job.n;
    // The vendor MatMul API supports large M in one task (captured M=64 and
    // M=400). The FC-shaped output geometry stores M in the 11-bit CNA height
    // field. M=1 uses a different task layout and is not supported here yet.
    // The chunked path splits M into tiles of at most 32 KiB of A data, so M
    // is only bounded by the Feature row geometry. 16384 covers the 16x16
    // block-transpose path (up to the library's 16384-block limit).
    if (m < 2 || m > 16384) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul currently supports 2 <= M <= 16384 (M=1 uses a separate layout)");
    }
    if (k < 16 || k % 16 != 0 || k > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul currently requires K to be a multiple of 16 up to 8192");
    }
    if (n < 8 || n % 8 != 0 || n > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul currently requires N to be a multiple of 8 up to 8192");
    }
    // The only supported result layout is the FP16 Feature [C=N,H=M,W=1]
    // ([N/4][align4(M)][4]). A may be a contiguous normal [M,K] FP16 matrix
    // or a native-A [K/4][align4(M)][4] FP16 matrix (feature [C=K,H=M,W=1]).
    // CBUF split: give A as many of the 8 data banks as the B weight block
    // does not need, so one CNA task can cover a larger A tile (up to the
    // 2047-row field limit). The historical 1/7 split limited A to 32 KiB and
    // split every larger MatMul into many small tasks.
    std::uint32_t data_banks = job.data_banks;
    if (data_banks == 0u) {
        const std::uint64_t b_bytes = static_cast<std::uint64_t>(k) * n * 2u;
        std::uint32_t wb = static_cast<std::uint32_t>((b_bytes + 32767u) / 32768u) + 1u;
        wb = std::min<std::uint32_t>(7u, std::max<std::uint32_t>(1u, wb));
        data_banks = 8u - wb;
        // A-native feature reads (unlike the normal-A path) were only proven
        // reliable with up to 2 data banks; larger tiles can silently return
        // wrong values on the RK3566 CNA. Keep the safe 64 KiB A tile.
        if (job.a_native && data_banks > 2u) data_banks = 2u;
    }
    if (data_banks > 7u || data_banks < 1u) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul data bank count must be between 1 and 7");
    }
    const std::uint32_t weight_banks = 8u - data_banks;
    const uint32_t a_storage_stride =
        job.a_native ? (job.a_storage_stride != 0u ? job.a_storage_stride : m)
                     : 0u;
    const std::uint64_t a_full_bytes = job.a_native
        ? required_bytes(static_cast<std::uint64_t>(k / 4u) *
                             a_storage_stride * 4u,
                         2)
        : required_bytes(static_cast<std::uint64_t>(m) * k, 2);
    if (!input.valid() || input.size_bytes() < job.a_offset + a_full_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 MatMul input buffer is smaller than the logical tensor");
    }
    // CNA reads at most 32 KiB of A data for one MatMul task. Larger M is
    // split into tiles; each tile writes a temporary Feature [N][rows] and a
    // DPU row copy places it into the full output Feature.
    uint32_t max_tile_rows =
        static_cast<std::uint32_t>((static_cast<std::uint64_t>(data_banks) * 32768u) /
                                   (k * 2u));
    // The CNA height/width field holds at most 2047 rows (the limit of the
    // original single-task path), so larger A tiles cannot be encoded even
    // when the extra data banks have room.
    max_tile_rows = std::min<std::uint32_t>(max_tile_rows, 2047u);
    max_tile_rows = std::max<std::uint32_t>(2u, (max_tile_rows / 4u) * 4u);
    if (m <= max_tile_rows) {
        const uint32_t data_w = job.a_native ? m : 1u;
        const uint32_t data_h = job.a_native ? 1u : m;
        const uint32_t grains = std::min<std::uint32_t>(data_h, 18u);
        const uint32_t line_stride = job.a_native ? a_storage_stride : k / 4u;
        const uint32_t surface_stride = job.a_native ? a_storage_stride : 1u;
        const uint32_t pixels = align4(m);
        encode_1x1_impl(program, input, native_weight, output, data_w, data_h,
                        m, 1u, k, n, grains, line_stride, surface_stride,
                        8u * pixels, 16u * pixels, 0u, job.a_native,
                        a_storage_stride, job.a_offset,
                        job.a_offset + a_full_bytes, data_banks, weight_banks);
        return;
    }
    if (max_tile_rows < 2u) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 MatMul K is too large to fit a 32 KiB A tile");
    }
    const std::uint64_t output_bytes = required_bytes(
        static_cast<std::uint64_t>(n / 4u) * align4(m) * 4u, 2);
    if (!output.valid() || output.size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "FP16 MatMul output buffer is smaller than the logical tensor");
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState, "MatMul has no device context");
    }
    const std::uint64_t temp_bytes = required_bytes(
        static_cast<std::uint64_t>(n / 4u) * align4(max_tile_rows) * 4u, 2);
    Buffer temp = DeviceAccess::allocate(state->device,
                                         static_cast<std::size_t>(temp_bytes), 0);
    ProgramAccess::retain(program, temp);
    ProgramAccess::retain(program, output);
    ProgramAccess::retain(program, input);
    ProgramAccess::retain(program, native_weight);

    // Choose a wide output row for the tiles: the DPU writes Feature pixels
    // ~3-5x faster with W>1 than W=1. We need a divisor of M that still lets
    // every tile use the full A bank budget (same tile count as the narrow
    // split), preferring the widest such divisor.
    const std::uint32_t min_tiles = (m + max_tile_rows - 1u) / max_tile_rows;
    std::uint32_t out_w = 1u;
    const std::uint32_t max_w =
        std::min<std::uint32_t>(2047u, max_tile_rows);
    for (std::uint32_t w = max_w; w >= 2u; --w) {
        if (m % w != 0u) continue;
        const std::uint32_t per = max_tile_rows / w;
        if (per == 0u) continue;
        const std::uint32_t units = m / w;
        if ((units + per - 1u) / per == min_tiles) {
            out_w = w;
            break;
        }
    }

    std::uint32_t m0 = 0;
    if (out_w > 1u) {
        const std::uint32_t per = max_tile_rows / out_w;
        const std::uint32_t units = m / out_w;
        std::uint32_t u0 = 0;
        while (u0 < units) {
            const std::uint32_t u = std::min(per, units - u0);
            const std::uint32_t len = u * out_w;
            const uint32_t data_w = job.a_native ? len : 1u;
            const uint32_t data_h = job.a_native ? 1u : len;
            const uint32_t grains = std::min<std::uint32_t>(data_h, 18u);
            const uint32_t line_stride = job.a_native ? a_storage_stride : k / 4u;
            const uint32_t surface_stride = job.a_native ? a_storage_stride : 1u;
            const uint32_t pixels = align4(len);
            const std::uint64_t a_offset = job.a_native
                ? static_cast<std::uint64_t>(m0) * 8u
                : static_cast<std::uint64_t>(m0) * k * 2u;
            encode_1x1_impl(program, input, native_weight, temp, data_w, data_h,
                            out_w, u, k, n, grains, line_stride, surface_stride,
                            8u * pixels, 16u * pixels, 0u, job.a_native,
                            a_storage_stride, job.a_offset + a_offset,
                            job.a_offset + a_full_bytes, data_banks, weight_banks);
            append_row_copy(program, temp, output, u, out_w, n, align4(len) * 8u,
                            align4(m) * 8u, static_cast<std::uint64_t>(m0) * 8u);
            m0 += len;
            u0 += u;
        }
    } else {
        while (m0 < m) {
            const std::uint32_t remaining = m - m0;
            std::uint32_t len = std::min(max_tile_rows, remaining);
            if (remaining - len == 1u) {
                if (len >= 3u) {
                    len -= 1u;
                } else {
                    throw Error(ErrorCode::Unsupported,
                                "FP16 MatMul cannot split M into tiles of at least 2");
                }
            }
            const uint32_t data_w = job.a_native ? len : 1u;
            const uint32_t data_h = job.a_native ? 1u : len;
            const uint32_t grains = std::min<std::uint32_t>(data_h, 18u);
            const uint32_t line_stride = job.a_native ? a_storage_stride : k / 4u;
            const uint32_t surface_stride = job.a_native ? a_storage_stride : 1u;
            const uint32_t pixels = align4(len);
            const std::uint64_t a_offset = job.a_native
                ? static_cast<std::uint64_t>(m0) * 8u
                : static_cast<std::uint64_t>(m0) * k * 2u;
            encode_1x1_impl(program, input, native_weight, temp, data_w, data_h,
                            1u, len, k, n, grains, line_stride, surface_stride,
                            8u * pixels, 16u * pixels, 0u, job.a_native,
                            a_storage_stride, job.a_offset + a_offset,
                            job.a_offset + a_full_bytes, data_banks, weight_banks);
            append_row_copy(program, temp, output, len, 1u, n, align4(len) * 8u,
                            align4(m) * 8u, static_cast<std::uint64_t>(m0) * 8u);
            m0 += len;
        }
    }
}

}  // namespace rknpu::arch::rk356x
