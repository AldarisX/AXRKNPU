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

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

// One DPU strided copy writes the native B block for one N-group (8 rows).
// The output feature view is C=K/4 (K/16 channel groups), H=8, W=4; its
// memory is [K/16][N0=8][K0=16]. The RDMA line/surface notches read a
// contiguous [N,K] row-major source as [N-group][8][K].
RawTask make_bpack_task(std::uint32_t source_addr, std::uint32_t dest_addr,
                        std::uint32_t k) {
    const std::uint32_t c = k / 4u;
    const std::uint32_t plane_bytes = align4(8u * 4u) * 8u;  // 256
    const std::uint32_t line_notch = (k / 4u - 4u) << 19;
    // Vendor B_layout=2 prepack uses SURF_NOTCH = -(14*K): K16->0xffffff20,
    // K32->0xfffffe40, K64->0xfffffc80, K128->0xfffff900.
    const std::uint32_t surface_notch =
        static_cast<std::uint32_t>(-(14 * static_cast<std::int64_t>(k)));
    RawTask task;
    task.op_idx = 0;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(69);
    auto z = [&body](std::uint64_t target, std::uint32_t offset) {
        reg(body, target, offset, 0);
    };

    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x48000002);
    z(kTargetDpu, 0x4014);
    reg(body, kTargetDpu, 0x4020, dest_addr);
    reg(body, kTargetDpu, 0x4024, plane_bytes);
    reg(body, kTargetDpu, 0x4030, 3);
    reg(body, kTargetDpu, 0x4034, 7);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c, ((c - 1u) << 16) | (c - 1u));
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
    reg(body, kTargetDpu, 0x40c0, plane_bytes);
    z(kTargetDpu, 0x40c4);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        z(kTargetDpu, offset);
    }

    reg(body, kTargetDpuRdma, 0x500c, 3);
    reg(body, kTargetDpuRdma, 0x5010, 7);
    reg(body, kTargetDpuRdma, 0x5014, c - 1u);
    reg(body, kTargetDpuRdma, 0x5018, source_addr);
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
    reg(body, kTargetDpuRdma, 0x5048, line_notch);
    reg(body, kTargetDpuRdma, 0x504c, surface_notch);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    return task;
}

}  // namespace

void encode_matmul_b_pack(Program& program, const MatMulBPackJob& job) {
    if (job.transposed == nullptr || job.native_b == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack requires source and destination buffers");
    }
    if (job.k == 0 || job.n == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack dimensions must be non-zero");
    }
    if (job.k % 16u != 0 || job.n % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B pack requires K % 16 == 0 and N % 8 == 0");
    }
    if (job.k > 8192 || job.n > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B pack exceeds the current dimension limit");
    }
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(job.k) * job.n * 2u;
    if (job.transposed->size_bytes() < bytes ||
        job.native_b->size_bytes() < bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack buffer is smaller than N*K*2");
    }
    const std::uint64_t source =
        BufferAccess::dma_address(*job.transposed);
    const std::uint64_t dest = BufferAccess::dma_address(*job.native_b);
    if (source == 0 || dest == 0 ||
        source > std::numeric_limits<std::uint32_t>::max() ||
        dest > std::numeric_limits<std::uint32_t>::max() ||
        source + bytes > (std::uint64_t{1} << 32) ||
        dest + bytes > (std::uint64_t{1} << 32)) {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B pack buffers are outside the 32-bit address window");
    }
    const std::uint32_t chunk_bytes = job.k * 16u;  // 8 rows * K * 2 bytes
    for (std::uint32_t group = 0; group < job.n / 8u; ++group) {
        RawTask task = make_bpack_task(
            static_cast<std::uint32_t>(source + group * chunk_bytes),
            static_cast<std::uint32_t>(dest + group * chunk_bytes), job.k);
        ProgramAccess::append(program, std::move(task));
    }
    ProgramAccess::retain(program, *job.transposed);
    ProgramAccess::retain(program, *job.native_b);
}


namespace {

RawTask make_layout_task(std::uint32_t src_addr, std::uint32_t dst_addr,
                         std::uint32_t in_w, std::uint32_t in_h,
                         std::uint32_t in_c, std::uint32_t in_line_notch,
                         std::uint32_t in_surface_notch, std::uint32_t out_w,
                         std::uint32_t out_h, std::uint32_t out_c,
                         std::uint32_t out_plane_bytes) {
    if (in_w == 0 || in_h == 0 || in_c == 0 || in_c % 4u != 0 ||
        out_w == 0 || out_h == 0 || out_c == 0 || out_c % 4u != 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout transform task geometry is invalid");
    }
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
    reg(body, kTargetDpu, 0x4024, out_plane_bytes);
    reg(body, kTargetDpu, 0x4030, out_w - 1u);
    reg(body, kTargetDpu, 0x4034, out_h - 1u);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c, ((out_c - 1u) << 16) | (out_c - 1u));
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
    reg(body, kTargetDpu, 0x40c0, out_plane_bytes);
    z(kTargetDpu, 0x40c4);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        z(kTargetDpu, offset);
    }
    reg(body, kTargetDpuRdma, 0x500c, in_w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, in_h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, in_c - 1u);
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
    reg(body, kTargetDpuRdma, 0x5048, in_line_notch);
    reg(body, kTargetDpuRdma, 0x504c, in_surface_notch);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    return task;
}

}  // namespace

void encode_layout_transform(Program& program, const LayoutTransformJob& job) {
    if (job.feature == nullptr || job.normal == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout transform feature and normal buffers are required");
    }
    if (job.c == 0 || job.t == 0 || job.c % 16u != 0 || job.c > 8192 ||
        job.t > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "layout transform requires C%16==0, C<=8192 and 1<=T<=8192");
    }
    const std::uint32_t aligned_t = align4(job.t);
    const std::uint64_t feature_bytes =
        static_cast<std::uint64_t>(job.c / 4u) * aligned_t * 8u;
    const std::uint64_t normal_bytes =
        static_cast<std::uint64_t>(job.t) * job.c * 2u;
    const Buffer& feature = *job.feature;
    const Buffer& normal = *job.normal;
    if (!feature.valid() || feature.size_bytes() < feature_bytes ||
        !normal.valid() || normal.size_bytes() < normal_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout transform buffers are smaller than the logical tensors");
    }
    const std::uint64_t feature_base = BufferAccess::dma_address(feature);
    const std::uint64_t normal_base = BufferAccess::dma_address(normal);
    for (std::uint64_t base : {feature_base, normal_base}) {
        if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
            (base & 15u) != 0) {
            throw Error(ErrorCode::Unsupported,
                        "layout transform buffers must be 16-byte aligned in the 32-bit window");
        }
    }
    if (feature_bytes > (std::uint64_t{1} << 32) - feature_base ||
        normal_bytes > (std::uint64_t{1} << 32) - normal_base) {
        throw Error(ErrorCode::Unsupported,
                    "layout transform buffers are outside the 32-bit window");
    }
    ProgramAccess::retain(program, feature);
    ProgramAccess::retain(program, normal);
    const std::uint32_t faddr = static_cast<std::uint32_t>(feature_base);
    const std::uint32_t naddr = static_cast<std::uint32_t>(normal_base);
    if (job.direction == LayoutTransformDirection::FeatureToNormal) {
        // One task per token row. Each RDMA group is one 4-lane pixel per
        // channel group; the surface notch skips the aligned plane padding.
        const std::uint32_t surface_notch = (aligned_t - 1u) * 8u;
        const std::uint32_t row_bytes = job.c * 2u;
        for (std::uint32_t token = 0; token < job.t; ++token) {
            RawTask task = make_layout_task(
                faddr + token * 8u, naddr + token * row_bytes, 1, 1, job.c, 0,
                surface_notch, job.c / 4u, 1, 4, row_bytes);
            ProgramAccess::append(program, std::move(task));
        }
    } else {
        // One task per 4-channel group. RDMA reads T rows of one pixel each;
        // the line notch skips the remaining C-4 columns of the normal row.
        const std::uint32_t line_notch = ((job.c - 4u) / 4u) << 19;
        const std::uint32_t plane_bytes = aligned_t * 8u;
        for (std::uint32_t group = 0; group < job.c / 4u; ++group) {
            RawTask task = make_layout_task(
                naddr + group * 8u, faddr + group * plane_bytes, 1, job.t, 4,
                line_notch, 0, 1, job.t, 4, plane_bytes);
            ProgramAccess::append(program, std::move(task));
        }
    }
}

void encode_feature_transpose(Program& program, const FeatureTransposeJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature transpose input and output buffers are required");
    }
    if (job.c == 0 || job.t == 0 || job.c % 4u != 0 || job.t % 4u != 0 ||
        job.c > 8192 || job.t > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose requires C%4==0, T%4==0, C<=8192, T<=8192");
    }
    const std::uint64_t blocks64 = static_cast<std::uint64_t>(job.c / 4u) * (job.t / 4u);
    if (blocks64 < 2u || blocks64 > 16384u) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose requires 2..16384 4x4 blocks");
    }
    const std::uint64_t bytes = static_cast<std::uint64_t>(job.c) * job.t * 2u;
    if (!job.input->valid() || job.input->size_bytes() < bytes ||
        !job.output->valid() || job.output->size_bytes() < bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature transpose buffers are smaller than the logical tensor");
    }
    // Block-transpose path. A Feature [C][T] is [C/4][T/4] blocks of 4x4
    // values; when T and C are multiples of 4 (already required above) the
    // whole input is a contiguous [blocks][16] FP16 matrix whose 16 columns
    // are (t_offset*4 + channel_offset). A 16x16 permutation MatMul transposes
    // each block and writes a Feature [16][blocks] ([4][blocks][4]); four
    // scatter copies then place the rows of each block grid into the output
    // Feature [T][C] ([T/4][C][4]). This replaces the old
    // feature_to_normal + pack + CxC identity MatMul path, whose identity
    // product cost O(C*T^2) MAC, with a fixed K=N=16 product.
    const std::uint32_t cb = job.c / 4u;
    const std::uint32_t tb = job.t / 4u;
    const std::uint64_t m_rows = static_cast<std::uint64_t>(cb) * tb;
    if (m_rows < 2u || m_rows > 16384u) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose block count is outside the supported range");
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "feature transpose has no device context");
    }
    const std::uint64_t input_base = BufferAccess::dma_address(*job.input);
    const std::uint64_t output_base = BufferAccess::dma_address(*job.output);
    if (input_base == 0 || output_base == 0 ||
        input_base > std::numeric_limits<std::uint32_t>::max() ||
        output_base > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose buffers are outside the 32-bit window");
    }
    if (bytes > (std::uint64_t{1} << 32) - input_base ||
        bytes > (std::uint64_t{1} << 32) - output_base) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose buffers are outside the 32-bit window");
    }

    const std::uint32_t out_plane_bytes = align4(job.c) * 8u;
    const std::uint32_t out_base = static_cast<std::uint32_t>(output_base);
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);

    // Grouping path: combine G consecutive 4x4 blocks along the block-column
    // axis into one super-row of 16*G values (the raw input is already
    // contiguous in that order). A block-diagonal (16G)x(16G) permutation
    // MatMul transposes all G blocks at once. G=2 keeps the A tile at 7 banks
    // (up to 2044 rows) with only 2x the MAC of the K=16 form; G=4 needs 4x
    // the MAC and fewer A tiles. The scatter still costs T/4 tasks, but the
    // per-(t_super, g) form lets each task cover the whole channel axis.
    constexpr std::uint32_t group = 4u;
    if (tb % group == 0u && group >= 2u) {
        const std::uint32_t tsuper = tb / group;
        const std::uint32_t m_super = cb * tsuper;
        const std::uint32_t width = 16u * group;
        if (m_super >= 2u && align4(m_super) <= 8191u) {
            Buffer perm_g = DeviceAccess::allocate(
                state->device, static_cast<std::size_t>(width) * width * 2u, 0);
            {
                std::vector<float> host(static_cast<std::size_t>(width) * width, 0.0f);
                for (std::uint32_t g = 0; g < group; ++g) {
                    for (std::uint32_t i = 0; i < 4u; ++i) {
                        for (std::uint32_t j = 0; j < 4u; ++j) {
                            const std::uint32_t k = g * 16u + i * 4u + j;
                            const std::uint32_t n = g * 16u + j * 4u + i;
                            host[static_cast<std::size_t>(k) * width + n] = 1.0f;
                        }
                    }
                }
                const std::vector<std::uint16_t> packed =
                    pack_matmul_weight_fp16(host, width, width);
                perm_g.write(packed.data(), packed.size() * 2u);
            }
            const std::uint64_t temp_bytes =
                static_cast<std::uint64_t>(width / 4u) * align4(m_super) * 4u * 2u;
            Buffer temp = DeviceAccess::allocate(state->device,
                                                 static_cast<std::size_t>(temp_bytes), 0);
            ProgramAccess::retain(program, perm_g);
            ProgramAccess::retain(program, temp);
            MatMulJob matmul;
            matmul.input = job.input;
            matmul.weight = &perm_g;
            matmul.output = &temp;
            matmul.m = m_super;
            matmul.k = width;
            matmul.n = width;
            matmul.a_native = false;
            matmul.data_banks = 7u;
            encode_matmul(program, matmul);
            const std::uint32_t ptemp = align4(m_super) * 8u;
            const std::uint32_t temp_base =
                static_cast<std::uint32_t>(BufferAccess::dma_address(temp));
            const std::uint32_t line_units = align4(m_super) - 1u;
            const std::uint32_t line_notch = line_units << 19;
            const std::int64_t surface_notch =
                static_cast<std::int64_t>(tsuper) * 8 -
                (3 * static_cast<std::int64_t>(ptemp) + 8);
            for (std::uint32_t ts = 0; ts < tsuper; ++ts) {
                for (std::uint32_t g = 0; g < group; ++g) {
                    const std::uint64_t src =
                        static_cast<std::uint64_t>(temp_base) +
                        static_cast<std::uint64_t>(4u * g) * ptemp +
                        static_cast<std::uint64_t>(ts) * 8u;
                    const std::uint64_t dst =
                        static_cast<std::uint64_t>(out_base) +
                        static_cast<std::uint64_t>(group * ts + g) * out_plane_bytes;
                    if (src > std::numeric_limits<std::uint32_t>::max() ||
                        dst > std::numeric_limits<std::uint32_t>::max()) {
                        throw Error(ErrorCode::Unsupported,
                                    "feature transpose grouped scatter address is out of range");
                    }
                    RawTask task = make_layout_task(
                        static_cast<std::uint32_t>(src),
                        static_cast<std::uint32_t>(dst),
                        1u, 4u, 4u * cb, line_notch,
                        static_cast<std::uint32_t>(surface_notch),
                        4u, cb, 4u, out_plane_bytes);
                    ProgramAccess::append(program, std::move(task));
                }
            }
            return;
        }
    }
    // Ungrouped fallback (T/4 not divisible by the group factor): 16x16
    // block-transpose permutation, packed into the native B layout.
    Buffer perm_weight = DeviceAccess::allocate(state->device, 16u * 16u * 2u, 0);
    {
        std::vector<float> perm_host(16u * 16u, 0.0f);
        for (std::uint32_t k = 0; k < 16u; ++k) {
            const std::uint32_t c_in = k % 4u;
            const std::uint32_t h_in = k / 4u;
            perm_host[k * 16u + (c_in * 4u + h_in)] = 1.0f;
        }
        const std::vector<std::uint16_t> packed =
            pack_matmul_weight_fp16(perm_host, 16u, 16u);
        perm_weight.write(packed.data(), packed.size() * 2u);
    }
    ProgramAccess::retain(program, perm_weight);
    auto make_temp_for_chunk = [&](std::uint32_t c0, std::uint32_t cbn) {
        const std::uint32_t m_chunk = cbn * tb;
        const std::uint64_t temp_bytes =
            static_cast<std::uint64_t>(16u / 4u) * align4(m_chunk) * 4u * 2u;
        Buffer temp = DeviceAccess::allocate(state->device,
                                             static_cast<std::size_t>(temp_bytes), 0);
        ProgramAccess::retain(program, temp);
        MatMulJob matmul;
        matmul.input = job.input;
        matmul.weight = &perm_weight;
        matmul.output = &temp;
        matmul.m = m_chunk;
        matmul.k = 16u;
        matmul.n = 16u;
        matmul.a_native = false;
        matmul.data_banks = 7u;
        matmul.a_offset = static_cast<std::uint64_t>(c0) * tb * 32u;
        encode_matmul(program, matmul);
        return temp;
    };

    // Two equivalent scatter orders exist; pick the one with fewer tasks.
    //   A: per (channel-plane c_b, output lane j) copy a column of t_b atoms.
    //      Needs 4 * (C/4) tasks and no line notch.
    //   B: per output plane t_b copy all channel rows of one block, using the
    //      input line notch for the temp plane stride and the surface notch
    //      for the block-row stride. The 13-bit line notch limits one MatMul
    //      chunk to 8188 blocks, so B splits C into chunks and costs
    //      t_b * ceil(C / (4 * chunk_rows)) tasks.
    const std::uint32_t tasks_a = 4u * cb;
    const std::uint32_t max_blocks = 8188u;  // align4(M) <= 8191 line-notch units
    const std::uint32_t cb_chunk = std::max(1u, std::min(cb, max_blocks / tb));
    const std::uint32_t chunks = (cb + cb_chunk - 1u) / cb_chunk;
    const std::uint32_t tasks_b = tb * chunks;
    if (tasks_b <= tasks_a) {
        for (std::uint32_t c0 = 0; c0 < cb; c0 += cb_chunk) {
            const std::uint32_t cbn = std::min(cb_chunk, cb - c0);
            Buffer temp = make_temp_for_chunk(c0, cbn);
            const std::uint32_t m_chunk = cbn * tb;
            const std::uint32_t align_m = align4(m_chunk);
            const std::uint32_t temp_plane_bytes = align_m * 8u;
            const std::uint32_t line_notch = (align_m - 1u) << 19;
            // Surface stride = (in_h-1)*line_stride + in_w*8 + surface_notch;
            // target one block row of t_b atoms (tb * 8 bytes).
            const std::int64_t surface_notch =
                static_cast<std::int64_t>(tb) * 8 -
                (3 * static_cast<std::int64_t>(temp_plane_bytes) + 8);
            const std::uint32_t temp_base =
                static_cast<std::uint32_t>(BufferAccess::dma_address(temp));
            const std::uint32_t dst_row = out_base + (c0 * 4u) * 8u;
            for (std::uint32_t t_b = 0; t_b < tb; ++t_b) {
                const std::uint64_t src =
                    static_cast<std::uint64_t>(temp_base) +
                    static_cast<std::uint64_t>(t_b) * 8u;
                const std::uint64_t dst =
                    static_cast<std::uint64_t>(dst_row) +
                    static_cast<std::uint64_t>(t_b) * out_plane_bytes;
                if (src > std::numeric_limits<std::uint32_t>::max() ||
                    dst > std::numeric_limits<std::uint32_t>::max()) {
                    throw Error(ErrorCode::Unsupported,
                                "feature transpose scatter address is out of range");
                }
                RawTask task = make_layout_task(
                    static_cast<std::uint32_t>(src),
                    static_cast<std::uint32_t>(dst),
                    1u, 4u, 4u * cbn, line_notch,
                    static_cast<std::uint32_t>(surface_notch),
                    4u, cbn, 4u, out_plane_bytes);
                ProgramAccess::append(program, std::move(task));
            }
        }
        return;
    }
    // Strategy A: one copy per (channel-plane, output lane) column of t_b atoms.
    {
        Buffer temp = make_temp_for_chunk(0, cb);
        const std::uint32_t align_m = align4(static_cast<std::uint32_t>(m_rows));
        const std::uint32_t temp_plane_bytes = align_m * 8u;
        const std::uint32_t temp_base =
            static_cast<std::uint32_t>(BufferAccess::dma_address(temp));
        for (std::uint32_t c_b = 0; c_b < cb; ++c_b) {
            for (std::uint32_t j = 0; j < 4u; ++j) {
                const std::uint64_t src =
                    static_cast<std::uint64_t>(temp_base) +
                    static_cast<std::uint64_t>(j) * temp_plane_bytes +
                    static_cast<std::uint64_t>(c_b) * tb * 8u;
                const std::uint64_t dst =
                    static_cast<std::uint64_t>(out_base) +
                    static_cast<std::uint64_t>(c_b * 4u + j) * 8u;
                if (src > std::numeric_limits<std::uint32_t>::max() ||
                    dst > std::numeric_limits<std::uint32_t>::max()) {
                    throw Error(ErrorCode::Unsupported,
                                "feature transpose scatter address is out of range");
                }
                RawTask task = make_layout_task(
                    static_cast<std::uint32_t>(src), static_cast<std::uint32_t>(dst),
                    1u, tb, 4u, 0u, 0u, 1u, 1u, 4u * tb, out_plane_bytes);
                ProgramAccess::append(program, std::move(task));
            }
        }
    }

}

}  // namespace rknpu::arch::rk356x
