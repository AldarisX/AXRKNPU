#include "arch/rk356x/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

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

std::uint32_t checked_dma(const Buffer& buffer, std::uint64_t required_bytes,
                          const char* what) {
    if (buffer.size_bytes() < required_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("FP16 elementwise ") + what +
                        " buffer is smaller than the logical tensor");
    }
    const std::uint64_t base = BufferAccess::dma_address(buffer);
    if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
        required_bytes > (std::uint64_t{1} << 32) - base) {
        throw Error(ErrorCode::Unsupported,
                    std::string("FP16 elementwise ") + what +
                        " is outside the 32-bit address window");
    }
    if ((base & 15u) != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 elementwise buffers must be 16-byte aligned");
    }
    return static_cast<std::uint32_t>(base);
}

}  // namespace

void encode_elementwise(Program& program, const ElementwiseJob& job) {
    if (job.input_a == nullptr || job.input_b == nullptr ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "elementwise inputs and output buffers are required");
    }
    if (job.h == 0 || job.w == 0 || job.c == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "elementwise geometry must be non-zero");
    }
    if (job.c % 16u != 0 || job.c > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 elementwise currently requires C % 16 == 0 and C <= 8192");
    }
    if (job.h > 8192 || job.w > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "elementwise geometry exceeds the DPU cube fields");
    }
    if (job.broadcast_b && job.op == ElementwiseOp::Sub) {
        throw Error(ErrorCode::Unsupported,
                    "per-channel broadcast subtraction is not implemented");
    }
    const std::uint64_t compact_pixels =
        static_cast<std::uint64_t>(job.h) * job.w;
    const std::uint32_t plane_pixels = align4(
        static_cast<std::uint32_t>(compact_pixels));
    const std::uint64_t plane_bytes = checked_bytes(
        static_cast<std::uint64_t>(plane_pixels) * 4u, 2,
        "elementwise channel group");
    if ((plane_bytes & 15u) != 0 || plane_bytes > 0x0ffffff0ull) {
        throw Error(ErrorCode::Unsupported,
                    "elementwise plane stride exceeds the DPU field");
    }
    const std::uint64_t tensor_bytes =
        (static_cast<std::uint64_t>(job.c) / 4u) * plane_bytes;
    if (tensor_bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "elementwise tensor is too large");
    }
    const bool broadcast_b = job.broadcast_b;
    // Broadcast mode expects a compact per-channel FP16 vector: one 4-lane
    // group per C2 atom with a plane stride of 8 bytes (C*2 bytes total).
    const std::uint64_t b_plane_bytes = broadcast_b
        ? 8ull
        : plane_bytes;
    const std::uint64_t b_tensor_bytes =
        (static_cast<std::uint64_t>(job.c) / 4u) * b_plane_bytes;
    const std::uint32_t a_addr = checked_dma(*job.input_a, tensor_bytes, "input A");
    const std::uint32_t b_addr = checked_dma(*job.input_b, b_tensor_bytes, "input B");
    const std::uint32_t out_addr = checked_dma(*job.output, tensor_bytes, "output");

    struct EwConfig {
        std::uint32_t ew_cfg;
        std::uint32_t data_format;
        std::uint32_t bs_cfg;
        std::uint32_t reg_4048;
        std::uint32_t rdma_feature;
    };
    EwConfig config{};
    switch (job.op) {
    case ElementwiseOp::Add:
        config = {0x100002d0u, 0x48000002u, 0x53u, 0x00000000u, 0x14041u};
        break;
    case ElementwiseOp::Sub:
        config = {0x100002d0u, 0x48000002u, 0x42u, 0xbc000000u, 0x14041u};
        break;
    case ElementwiseOp::Mul:
        config = {0x100002c4u, 0x48000002u, 0x53u, 0x00000000u, 0x14041u};
        break;
    case ElementwiseOp::Div:
        config = {0x100003d8u, 0x24000002u, 0x53u, 0x00000000u, 0xc041u};
        break;
    case ElementwiseOp::Max:
        config = {0x100002c0u, 0x48000002u, 0x53u, 0x00000000u, 0x14041u};
        break;
    }

    if (broadcast_b) {
        config.ew_cfg &= ~0x10000000u;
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
    const std::uint32_t channel_field = job.c - 1u;
    const std::uint32_t plane_field = static_cast<std::uint32_t>(plane_bytes);
    // With the Sub EW configuration the hardware computes second - first.
    // Swap the two operand addresses so the operator exposes A - B.
    std::uint32_t first_addr = a_addr;
    std::uint32_t second_addr = b_addr;
    if (job.op == ElementwiseOp::Sub && !broadcast_b) {
        first_addr = b_addr;
        second_addr = a_addr;
    }
    // The inputs use align4(H*W) planes, while the RDMA channel walk is
    // compact by default. 0x504c is the per-plane notch (padding gap).
    const std::uint32_t input_notch =
        static_cast<std::uint32_t>(plane_bytes) -
        static_cast<std::uint32_t>(compact_pixels * 8u);

    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, config.data_format);
    z(kTargetDpu, 0x4014);
    reg(body, kTargetDpu, 0x4020, out_addr);
    reg(body, kTargetDpu, 0x4024, plane_field);
    reg(body, kTargetDpu, 0x4030, job.w - 1u);
    reg(body, kTargetDpu, 0x4034, job.h - 1u);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c,
        channel_field | (channel_field << 16));
    reg(body, kTargetDpu, 0x4040, config.bs_cfg);
    z(kTargetDpu, 0x4044);
    reg(body, kTargetDpu, 0x4048, config.reg_4048);
    z(kTargetDpu, 0x404c);
    reg(body, kTargetDpu, 0x4050, 0x00000002);
    z(kTargetDpu, 0x4054);
    reg(body, kTargetDpu, 0x4060, 0x00000053);
    z(kTargetDpu, 0x4064);
    z(kTargetDpu, 0x4068);
    z(kTargetDpu, 0x406c);
    reg(body, kTargetDpu, 0x4070, config.ew_cfg);
    z(kTargetDpu, 0x4074);
    reg(body, kTargetDpu, 0x4078, 0x00000001);
    z(kTargetDpu, 0x407c);
    z(kTargetDpu, 0x4080);
    reg(body, kTargetDpu, 0x4084, 0x00000001);
    z(kTargetDpu, 0x4088);
    z(kTargetDpu, 0x4090);
    z(kTargetDpu, 0x4094);
    z(kTargetDpu, 0x4098);
    z(kTargetDpu, 0x409c);
    z(kTargetDpu, 0x40a0);
    z(kTargetDpu, 0x40a4);
    z(kTargetDpu, 0x40a8);
    z(kTargetDpu, 0x40ac);
    reg(body, kTargetDpu, 0x40c0, plane_field);
    z(kTargetDpu, 0x40c4);
    z(kTargetDpu, 0x4100);
    z(kTargetDpu, 0x4104);
    z(kTargetDpu, 0x4108);
    z(kTargetDpu, 0x410c);
    z(kTargetDpu, 0x4110);
    z(kTargetDpu, 0x4114);
    z(kTargetDpu, 0x4118);
    z(kTargetDpu, 0x411c);
    z(kTargetDpu, 0x4120);
    z(kTargetDpu, 0x4124);
    z(kTargetDpu, 0x4128);
    z(kTargetDpu, 0x412c);
    reg(body, kTargetDpuRdma, 0x500c, job.w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, job.h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, channel_field);
    reg(body, kTargetDpuRdma, 0x5018, first_addr);
    reg(body, kTargetDpuRdma, 0x501c, 0x00000001);
    z(kTargetDpuRdma, 0x5020);
    z(kTargetDpuRdma, 0x5024);
    reg(body, kTargetDpuRdma, 0x5028, 0x00000001);
    z(kTargetDpuRdma, 0x502c);
    z(kTargetDpuRdma, 0x5030);
    reg(body, kTargetDpuRdma, 0x5034,
        broadcast_b ? 0x00000004u : 0x40000004u);
    reg(body, kTargetDpuRdma, 0x5038, second_addr);
    reg(body, kTargetDpuRdma, 0x503c,
        static_cast<std::uint32_t>(b_plane_bytes) - 8u);
    reg(body, kTargetDpuRdma, 0x5040, static_cast<std::uint32_t>(b_plane_bytes));
    reg(body, kTargetDpuRdma, 0x5044, config.rdma_feature);
    z(kTargetDpuRdma, 0x5048);
    reg(body, kTargetDpuRdma, 0x504c, input_notch);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);

    ProgramAccess::retain(program, *job.input_a);
    ProgramAccess::retain(program, *job.input_b);
    ProgramAccess::retain(program, *job.output);
    ProgramAccess::append(program, std::move(task));
}

}  // namespace rknpu::arch::rk356x
