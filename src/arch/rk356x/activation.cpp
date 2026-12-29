#include "arch/rk356x/encoders.hpp"
#include "arch/rk356x/sigmoid_lut.hpp"
#include "arch/rk356x/exp_lut.hpp"
#include "arch/rk356x/exp2_lut.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"
#include "uapi.hpp"

#include <array>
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

std::uint64_t checked_bytes(std::uint64_t elements, std::uint64_t element_size,
                            const char* what) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / element_size ||
        elements * element_size > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, std::string(what) + " is too large");
    }
    return elements * element_size;
}

// Vendor LUT loaders are DPU-only tasks that write a 514-entry table through
// LUT_ACCESS_CFG/LUT_ACCESS_DATA. The LE table is selected for the negative
// branch and the LO table for the positive branch.
RawTask make_lut_loader(bool lo_table, std::uint32_t dummy_addr,
                        const std::array<std::uint32_t, 514>& table) {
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

    reg(body, kTargetDpu, 0x4100, lo_table ? 0x00030000u : 0x00020000u);
    for (std::uint32_t value : table) {
        reg(body, kTargetDpu, 0x4104, value);
    }
    return task;
}

RawTask make_sigmoid_lut_task(std::uint32_t h, std::uint32_t w,
                              std::uint32_t c, std::uint32_t input_addr,
                              std::uint32_t intermediate_addr) {
    RawTask task;
    task.op_idx = 1;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(69);

    const std::uint32_t pixels = align4(h * w);
    reg(body, kTargetDpu, 0x4004, 0x00000030);
    reg(body, kTargetDpuRdma, 0x5004, 0x00000030);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0xa8000002);  // FP32 LUT-domain output
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, intermediate_addr);
    reg(body, kTargetDpu, 0x4024, pixels * 16u);
    reg(body, kTargetDpu, 0x4030, w - 1u);
    reg(body, kTargetDpu, 0x4034, h - 1u);
    reg(body, kTargetDpu, 0x4038, 0);
    reg(body, kTargetDpu, 0x403c, ((c - 1u) << 16) | (c - 1u));
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0);
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, 2);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, 0x00000048);  // LUT input branch config
    reg(body, kTargetDpu, 0x4064, 0x80000000);
    reg(body, kTargetDpu, 0x4068, 0x69120000);
    reg(body, kTargetDpu, 0x406c, 0);
    reg(body, kTargetDpu, 0x4070, 0x00000300);  // EW LUT path
    reg(body, kTargetDpu, 0x4074, 0);
    reg(body, kTargetDpu, 0x4078, 1);
    reg(body, kTargetDpu, 0x407c, 0);
    reg(body, kTargetDpu, 0x4080, 0);
    reg(body, kTargetDpu, 0x4084, 1);
    reg(body, kTargetDpu, 0x4088, 0);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }
    reg(body, kTargetDpu, 0x40c0, pixels * 16u);
    reg(body, kTargetDpu, 0x40c4, 0);
    reg(body, kTargetDpu, 0x4100, 0);
    reg(body, kTargetDpu, 0x4104, 0);
    reg(body, kTargetDpu, 0x4108, 0x68);
    reg(body, kTargetDpu, 0x410c, 0x50500);
    reg(body, kTargetDpu, 0x4110, 0xffffc000);
    reg(body, kTargetDpu, 0x4114, 0);
    reg(body, kTargetDpu, 0x4118, 0);
    reg(body, kTargetDpu, 0x411c, 0x4000);
    reg(body, kTargetDpu, 0x4120, 0x5a43);
    reg(body, kTargetDpu, 0x4124, 0x16);
    reg(body, kTargetDpu, 0x4128, 0);
    reg(body, kTargetDpu, 0x412c, 0);

    reg(body, kTargetDpuRdma, 0x500c, w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, c - 1u);
    reg(body, kTargetDpuRdma, 0x5018, input_addr);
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
    reg(body, kTargetDpuRdma, 0x5044, 0x00014041);
    reg(body, kTargetDpuRdma, 0x5048, 0);
    reg(body, kTargetDpuRdma, 0x504c, (pixels - h * w) * 8u);
    reg(body, kTargetDpuRdma, 0x5064, 0);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    return task;
}

RawTask make_fp32_to_fp16_converter(std::uint32_t h, std::uint32_t w,
                                    std::uint32_t c,
                                    std::uint32_t intermediate_addr,
                                    std::uint32_t output_addr) {
    RawTask task;
    task.op_idx = 1;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(69);

    const std::uint32_t pixels = align4(h * w);
    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x54000002);
    reg(body, kTargetDpu, 0x4014, 0);
    reg(body, kTargetDpu, 0x4020, output_addr);
    reg(body, kTargetDpu, 0x4024, pixels * 8u);
    reg(body, kTargetDpu, 0x4030, w - 1u);
    reg(body, kTargetDpu, 0x4034, h - 1u);
    reg(body, kTargetDpu, 0x4038, 0);
    reg(body, kTargetDpu, 0x403c, ((c - 1u) << 16) | (c - 1u));
    reg(body, kTargetDpu, 0x4040, 0x00000042);
    reg(body, kTargetDpu, 0x4044, 0);
    reg(body, kTargetDpu, 0x4048, 0x1da80000u);  // 1/32768 LUT-domain scale
    reg(body, kTargetDpu, 0x404c, 0);
    reg(body, kTargetDpu, 0x4050, 2);
    reg(body, kTargetDpu, 0x4054, 0);
    reg(body, kTargetDpu, 0x4060, 0x00000042);
    reg(body, kTargetDpu, 0x4064, 0);
    reg(body, kTargetDpu, 0x4068, 0x1da80000u);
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
    reg(body, kTargetDpu, 0x40c0, pixels * 8u);
    reg(body, kTargetDpu, 0x40c4, 0);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        reg(body, kTargetDpu, offset, 0);
    }

    reg(body, kTargetDpuRdma, 0x500c, w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, c - 1u);
    reg(body, kTargetDpuRdma, 0x5018, intermediate_addr);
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
    reg(body, kTargetDpuRdma, 0x5044, 0x0002c041);
    reg(body, kTargetDpuRdma, 0x5048, 0);
    reg(body, kTargetDpuRdma, 0x504c, (pixels - h * w) * 16u);
    reg(body, kTargetDpuRdma, 0x5064, 0);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    return task;
}

}  // namespace

void encode_activation(Program& program, const ActivationJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "activation input and output buffers are required");
    }
    if (job.op != ActivationOp::Sigmoid && job.op != ActivationOp::Exp &&
        job.op != ActivationOp::Exp2) {
        throw Error(ErrorCode::Unsupported,
                    "standalone activation is not implemented for this operation");
    }
    const std::uint32_t h = job.h;
    const std::uint32_t w = job.w;
    const std::uint32_t c = job.c;
    if (h == 0 || w == 0 || c == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "activation geometry must be non-zero");
    }
    if (h > 2047 || w > 2047 || c > 8192 || c % 4 != 0) {
        throw Error(ErrorCode::Unsupported,
                    "standalone LUT activation exceeds the current geometry limits");
    }
    const std::uint32_t pixels = align4(h * w);
    const std::uint64_t input_bytes = checked_bytes(
        static_cast<std::uint64_t>(c / 4u) * pixels * 4u, 2,
        "activation input");
    const std::uint64_t output_bytes = checked_bytes(
        static_cast<std::uint64_t>(c / 4u) * pixels * 4u, 2,
        "activation output");
    const std::uint64_t intermediate_bytes = checked_bytes(
        static_cast<std::uint64_t>(c / 4u) * pixels * 4u, 4,
        "activation intermediate");
    if (job.input->size_bytes() < input_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "activation input buffer is too small");
    }
    if (job.output->size_bytes() < output_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "activation output buffer is too small");
    }
    const std::uint64_t input_addr = BufferAccess::dma_address(*job.input);
    const std::uint64_t output_addr = BufferAccess::dma_address(*job.output);
    if (input_addr == 0 || input_addr > std::numeric_limits<std::uint32_t>::max() ||
        output_addr == 0 || output_addr > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "activation buffers are outside the 32-bit address window");
    }

    Buffer intermediate = DeviceAccess::allocate(
        ProgramAccess::state(program).device, intermediate_bytes, 2);
    const std::uint64_t intermediate_addr =
        BufferAccess::dma_address(intermediate);
    if (intermediate_addr == 0 ||
        intermediate_addr > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "activation intermediate is outside the 32-bit address window");
    }

    const auto& le_table = job.op == ActivationOp::Exp2
        ? exp2_lut::kLeTable
        : (job.op == ActivationOp::Exp ? exp_lut::kLeTable
                                      : sigmoid_lut::kLeTable);
    const auto& lo_table = job.op == ActivationOp::Exp2
        ? exp2_lut::kLoTable
        : (job.op == ActivationOp::Exp ? exp_lut::kLoTable
                                      : sigmoid_lut::kLoTable);
    RawTask le = make_lut_loader(false,
                                 static_cast<std::uint32_t>(intermediate_addr),
                                 le_table);
    RawTask lo = make_lut_loader(true,
                                 static_cast<std::uint32_t>(intermediate_addr),
                                 lo_table);
    RawTask lut = make_sigmoid_lut_task(
        h, w, c, static_cast<std::uint32_t>(input_addr),
        static_cast<std::uint32_t>(intermediate_addr));
    RawTask convert = make_fp32_to_fp16_converter(
        h, w, c, static_cast<std::uint32_t>(intermediate_addr),
        static_cast<std::uint32_t>(output_addr));

    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);
    ProgramAccess::retain(program, intermediate);
    ProgramAccess::append(program, std::move(le));
    ProgramAccess::append(program, std::move(lo));
    ProgramAccess::append(program, std::move(lut));
    ProgramAccess::append(program, std::move(convert));
    ProgramAccess::state(program).job_flags = kJobPc;
}


}  // namespace rknpu::arch::rk356x
