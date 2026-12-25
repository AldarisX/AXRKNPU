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

namespace {

std::uint32_t copy_dma(const Buffer& buffer, const char* what) {
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("feature transpose ") + what + " buffer is invalid");
    }
    const std::uint64_t base = BufferAccess::dma_address(buffer);
    if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
        (base & 15u) != 0) {
        throw Error(ErrorCode::Unsupported,
                    std::string("feature transpose ") + what +
                        " is outside the aligned 32-bit window");
    }
    return static_cast<std::uint32_t>(base);
}

void append_raw_block_copy(Program& program, std::uint32_t src_addr,
                           std::uint32_t dst_addr, std::uint32_t len) {
    const std::uint32_t row_bytes = 32u;
    RawTask task = make_layout_task(src_addr, dst_addr, 4u, len, 4u, 0u, 0u, 4u,
                                    len, 4u, row_bytes * len);
    ProgramAccess::append(program, std::move(task));
}

}  // namespace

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
    // Fast path for attention-sized transposes: Feature [C][T] -> normal
    // [T][C] (T DPU tasks, not C*T/16 blocks), pack that as B^T -> native B,
    // then multiply by a CxC identity to get the transposed Feature [T][C].
    // MatMul's CNA tiles large M/K automatically; for 400x400 this replaces
    // ~10000 tiny layout tasks with 400 F2N tasks + 50 pack tasks + one MatMul.
    if (job.c % 16u == 0u && job.t % 8u == 0u && job.c <= 1024u) {
        auto state = ProgramAccess::shared_state(program);
        if (!state || !state->device) {
            throw Error(ErrorCode::InvalidState,
                        "feature transpose has no device context");
        }
        Buffer normal_in = DeviceAccess::allocate(state->device, bytes, 0);
        Buffer native_b = DeviceAccess::allocate(state->device, bytes, 0);
        const std::uint64_t identity_bytes =
            static_cast<std::uint64_t>(job.c) * job.c * 2u;
        Buffer identity = DeviceAccess::allocate(state->device, identity_bytes, 0);
        ProgramAccess::retain(program, normal_in);
        ProgramAccess::retain(program, native_b);
        ProgramAccess::retain(program, identity);
        LayoutTransformJob f2n;
        f2n.feature = job.input;
        f2n.normal = &normal_in;
        f2n.c = job.c;
        f2n.t = job.t;
        f2n.direction = LayoutTransformDirection::FeatureToNormal;
        encode_layout_transform(program, f2n);
        MatMulBPackJob pack;
        pack.transposed = &normal_in;
        pack.native_b = &native_b;
        pack.k = job.c;
        pack.n = job.t;
        encode_matmul_b_pack(program, pack);
        std::vector<std::uint16_t> diag(static_cast<std::size_t>(job.c) * job.c, 0);
        for (std::uint32_t i = 0; i < job.c; ++i)
            diag[static_cast<std::size_t>(i) * job.c + i] = 0x3c00u;  // FP16 1.0
        identity.write(diag.data(), diag.size() * sizeof(std::uint16_t));
        MatMulJob mm;
        mm.input = &identity;
        mm.weight = &native_b;
        mm.output = job.output;
        mm.m = job.c;
        mm.k = job.c;
        mm.n = job.t;
        mm.a_native = false;
        encode_matmul(program, mm);
        return;
    }
    const std::uint32_t cb = job.c / 4u;
    const std::uint32_t tb = job.t / 4u;
    const std::uint32_t blocks = static_cast<std::uint32_t>(blocks64);
    const std::uint32_t input_addr = copy_dma(*job.input, "input");
    const std::uint32_t output_addr = copy_dma(*job.output, "output");
    if (bytes > (std::uint64_t{1} << 32) - input_addr ||
        bytes > (std::uint64_t{1} << 32) - output_addr) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose buffers are outside the 32-bit window");
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "feature transpose has no device context");
    }
    constexpr std::uint32_t kChunkBlocks = 256u;
    Buffer temp_normal_in =
        DeviceAccess::allocate(state->device, kChunkBlocks * 32u, 0);
    Buffer temp_normal_out =
        DeviceAccess::allocate(state->device, kChunkBlocks * 32u, 0);
    Buffer temp_feature_in =
        DeviceAccess::allocate(state->device, kChunkBlocks * 32u, 0);
    Buffer temp_feature_out =
        DeviceAccess::allocate(state->device, kChunkBlocks * 32u, 0);
    Buffer processed = DeviceAccess::allocate(state->device, bytes, 0);
    Buffer perm_weight = DeviceAccess::allocate(state->device, 16u * 16u * 2u, 0);
    ProgramAccess::retain(program, temp_normal_in);
    ProgramAccess::retain(program, temp_normal_out);
    ProgramAccess::retain(program, temp_feature_in);
    ProgramAccess::retain(program, temp_feature_out);
    ProgramAccess::retain(program, processed);
    ProgramAccess::retain(program, perm_weight);
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);

    // Build the 16x16 permutation B that transposes each 4x4 block:
    // source channel k = h_in*4 + c_in -> target channel j = c_in*4 + h_in.
    std::vector<float> perm_host(16u * 16u, 0.0f);
    for (std::uint32_t k = 0; k < 16u; ++k) {
        const std::uint32_t c_in = k % 4u;
        const std::uint32_t h_in = k / 4u;
        const std::uint32_t j = c_in * 4u + h_in;
        perm_host[k * 16u + j] = 1.0f;
    }
    const std::vector<std::uint16_t> perm_packed =
        pack_matmul_weight_fp16(perm_host, 16u, 16u);
    perm_weight.write(perm_packed.data(), perm_packed.size() * 2u);

    const std::uint32_t temp_in_addr = copy_dma(temp_normal_in, "temp normal input");
    const std::uint32_t temp_out_addr = copy_dma(temp_normal_out, "temp normal output");
    const std::uint32_t processed_addr = copy_dma(processed, "processed");

    // Step 1: transpose each 4x4 block in chunks. Each chunk is treated as a
    // normal [len][16] matrix, converted to a C=16 feature, permuted by a
    // 16x16 MatMul, and converted back to normal blocks, then copied into the
    // processed buffer.
    std::uint32_t start = 0;
    while (start < blocks) {
        const std::uint32_t remaining = blocks - start;
        std::uint32_t len = std::min(kChunkBlocks, remaining);
        if (remaining - len == 1u) {
            len -= 1u;  // MatMul M=1 is unsupported; leave at least 2 blocks.
        }
        const std::uint32_t aligned_len = align4(len);
        append_raw_block_copy(program, input_addr + start * 32u, temp_in_addr, len);
        LayoutTransformJob to_feature;
        to_feature.feature = &temp_feature_in;
        to_feature.normal = &temp_normal_in;
        to_feature.c = 16u;
        to_feature.t = len;
        to_feature.direction = LayoutTransformDirection::NormalToFeature;
        encode_layout_transform(program, to_feature);

        MatMulJob matmul;
        matmul.input = &temp_feature_in;
        matmul.weight = &perm_weight;
        matmul.output = &temp_feature_out;
        matmul.m = len;
        matmul.k = 16u;
        matmul.n = 16u;
        matmul.a_native = true;
        matmul.a_storage_stride = aligned_len;
        encode_matmul(program, matmul);

        LayoutTransformJob to_normal;
        to_normal.feature = &temp_feature_out;
        to_normal.normal = &temp_normal_out;
        to_normal.c = 16u;
        to_normal.t = len;
        to_normal.direction = LayoutTransformDirection::FeatureToNormal;
        encode_layout_transform(program, to_normal);
        append_raw_block_copy(program, temp_out_addr, processed_addr + start * 32u,
                              len);
        start += len;
    }

    // Step 2: reorder the block grid from [c_b][t_b] to [t_b][c_b]. Each DPU
    // task writes one target group plane (a full C-row block column).
    const std::uint32_t line_field = (tb - 1u) * 4u;
    if (line_field > 8191u) {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose block-grid notch exceeds the RDMA field");
    }
    const std::uint32_t line_notch = line_field << 19;
    const std::uint32_t plane_bytes = cb * 32u;
    for (std::uint32_t tbi = 0; tbi < tb; ++tbi) {
        RawTask task = make_layout_task(
            processed_addr + tbi * 32u, output_addr + tbi * plane_bytes, 4u, cb,
            4u, line_notch, 0u, 4u, cb, 4u, plane_bytes);
        ProgramAccess::append(program, std::move(task));
    }
}

}  // namespace rknpu::arch::rk356x
