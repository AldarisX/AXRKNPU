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

struct CopyPlanes {
    std::uint32_t input_bytes;
    std::uint32_t output_bytes;
};

CopyPlanes plane_layout(std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0 || h > 8192 || w > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "concat/split geometry exceeds the DPU cube fields");
    }
    const std::uint64_t plane_pixels =
        static_cast<std::uint64_t>(h) * w;
    const std::uint64_t input_bytes =
        checked_bytes(plane_pixels * 4u, 2, "concat/split input channel group");
    const std::uint64_t output_bytes = checked_bytes(
        static_cast<std::uint64_t>(align4(static_cast<std::uint32_t>(plane_pixels))) *
            4u,
        2, "concat/split output channel group");
    // The copy RDMA walks input channel groups compactly (H*W pixels per
    // 4-channel plane), while the DPU writes the output with the usual
    // align4(H*W) plane stride. These differ when H*W is not a multiple of 4.
    if ((output_bytes & 15u) != 0 || output_bytes > 0x0ffffff0ull) {
        throw Error(ErrorCode::Unsupported,
                    "concat/split output plane stride exceeds the DPU field");
    }
    if (input_bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "concat/split input channel group is too large");
    }
    return {static_cast<std::uint32_t>(input_bytes),
            static_cast<std::uint32_t>(output_bytes)};
}

std::uint32_t checked_dma(const Buffer& buffer, std::uint64_t required_bytes,
                          const char* what) {
    if (buffer.size_bytes() < required_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("FP16 concat/split ") + what +
                        " buffer is smaller than the copied channel range");
    }
    const std::uint64_t base = BufferAccess::dma_address(buffer);
    if (base == 0 || base > std::numeric_limits<std::uint32_t>::max() ||
        required_bytes > (std::uint64_t{1} << 32) - base) {
        throw Error(ErrorCode::Unsupported,
                    std::string("FP16 concat/split ") + what +
                        " is outside the 32-bit address window");
    }
    if ((base & 15u) != 0) {
        throw Error(ErrorCode::Unsupported,
                    "FP16 concat/split buffers must be 16-byte aligned");
    }
    return static_cast<std::uint32_t>(base);
}

RawTask make_copy_task(std::uint32_t out_addr, std::uint32_t in_addr,
                       std::uint32_t h, std::uint32_t w,
                       std::uint32_t channels, std::uint32_t plane_bytes,
                       std::uint32_t input_notch) {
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
    const std::uint32_t channel_field = channels - 1u;

    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x48000002);
    z(kTargetDpu, 0x4014);
    reg(body, kTargetDpu, 0x4020, out_addr);
    reg(body, kTargetDpu, 0x4024, plane_bytes);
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
    reg(body, kTargetDpu, 0x40c0, plane_bytes);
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
    reg(body, kTargetDpuRdma, 0x500c, w - 1u);
    reg(body, kTargetDpuRdma, 0x5010, h - 1u);
    reg(body, kTargetDpuRdma, 0x5014, channel_field);
    reg(body, kTargetDpuRdma, 0x5018, in_addr);
    reg(body, kTargetDpuRdma, 0x501c, 0x00000001);
    z(kTargetDpuRdma, 0x5020);
    z(kTargetDpuRdma, 0x5024);
    reg(body, kTargetDpuRdma, 0x5028, 0x00000001);
    z(kTargetDpuRdma, 0x502c);
    z(kTargetDpuRdma, 0x5030);
    reg(body, kTargetDpuRdma, 0x5034, 0x00000001);
    z(kTargetDpuRdma, 0x5038);
    z(kTargetDpuRdma, 0x503c);
    z(kTargetDpuRdma, 0x5040);
    reg(body, kTargetDpuRdma, 0x5044, 0x00014041);
    z(kTargetDpuRdma, 0x5048);
    reg(body, kTargetDpuRdma, 0x504c, input_notch);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    return task;
}

void check_channel_count(std::uint32_t channels, const char* what) {
    if (channels == 0 || channels % 16u != 0 || channels > 8192) {
        throw Error(ErrorCode::Unsupported,
                    std::string("FP16 concat/split ") + what +
                        " must be a multiple of 16 and at most 8192 channels");
    }
}

}  // namespace

void encode_concat(Program& program, const ConcatJob& job) {
    if (job.inputs.empty() || job.inputs.size() != job.input_channels.size() ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "concat requires matching input buffers/channels and one output");
    }
    const CopyPlanes planes = plane_layout(job.h, job.w);
    if (job.input_layout != FeatureLayout::Compact &&
        job.input_layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown concat input layout");
    }
    const std::uint32_t input_plane_bytes =
        job.input_layout == FeatureLayout::Aligned ? planes.output_bytes
                                                    : planes.input_bytes;
    const std::uint32_t input_notch = input_plane_bytes - planes.input_bytes;
    std::uint64_t total_channels = 0;
    for (std::uint32_t channels : job.input_channels) {
        check_channel_count(channels, "input");
        total_channels += channels;
        if (total_channels > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported, "concat output is too large");
        }
    }
    if (total_channels != job.output_channels) {
        throw Error(ErrorCode::InvalidArgument,
                    "concat output channel count does not match the inputs");
    }
    for (const Buffer* input : job.inputs) {
        if (input == nullptr) {
            throw Error(ErrorCode::InvalidArgument,
                        "concat input buffer is missing");
        }
    }

    std::vector<RawTask> tasks;
    tasks.reserve(job.inputs.size());
    std::uint32_t out_start = 0;
    for (std::size_t i = 0; i < job.inputs.size(); ++i) {
        const std::uint32_t channels = job.input_channels[i];
        const std::uint64_t input_bytes =
            (static_cast<std::uint64_t>(channels) / 4u) * input_plane_bytes;
        const std::uint64_t output_required =
            (static_cast<std::uint64_t>(out_start + channels) / 4u) * planes.output_bytes;
        const std::uint32_t in_addr = checked_dma(*job.inputs[i], input_bytes,
                                                  "input");
        const std::uint32_t out_addr = checked_dma(*job.output, output_required,
                                                   "output");
        const std::uint32_t out_pointer = static_cast<std::uint32_t>(
            out_addr + (static_cast<std::uint64_t>(out_start) / 4u) *
                           planes.output_bytes);
        tasks.push_back(make_copy_task(out_pointer, in_addr, job.h, job.w,
                                       channels, planes.output_bytes,
                                       input_notch));
        out_start += channels;
    }

    ProgramAccess::retain(program, *job.output);
    for (const Buffer* input : job.inputs) {
        ProgramAccess::retain(program, *input);
    }
    for (RawTask& task : tasks) {
        ProgramAccess::append(program, std::move(task));
    }
}

void encode_split(Program& program, const SplitJob& job) {
    if (job.input == nullptr || job.outputs.empty() ||
        job.outputs.size() != job.output_channels.size()) {
        throw Error(ErrorCode::InvalidArgument,
                    "split requires one input and matching output buffers/channels");
    }
    const CopyPlanes planes = plane_layout(job.h, job.w);
    if (job.input_layout != FeatureLayout::Compact &&
        job.input_layout != FeatureLayout::Aligned) {
        throw Error(ErrorCode::Unsupported, "unknown split input layout");
    }
    const std::uint32_t input_plane_bytes =
        job.input_layout == FeatureLayout::Aligned ? planes.output_bytes
                                                    : planes.input_bytes;
    const std::uint32_t input_notch = input_plane_bytes - planes.input_bytes;
    check_channel_count(job.input_channels, "input");
    std::uint64_t total_channels = 0;
    for (std::uint32_t channels : job.output_channels) {
        check_channel_count(channels, "output");
        total_channels += channels;
    }
    if (total_channels != job.input_channels) {
        throw Error(ErrorCode::InvalidArgument,
                    "split outputs do not sum to the input channel count");
    }
    for (const Buffer* output : job.outputs) {
        if (output == nullptr) {
            throw Error(ErrorCode::InvalidArgument,
                        "split output buffer is missing");
        }
    }

    const std::uint64_t input_bytes =
        (static_cast<std::uint64_t>(job.input_channels) / 4u) * input_plane_bytes;
    const std::uint32_t in_addr = checked_dma(*job.input, input_bytes, "input");
    std::vector<RawTask> tasks;
    tasks.reserve(job.outputs.size());
    std::uint32_t in_start = 0;
    for (std::size_t i = 0; i < job.outputs.size(); ++i) {
        const std::uint32_t channels = job.output_channels[i];
        const std::uint64_t output_bytes =
            (static_cast<std::uint64_t>(channels) / 4u) * planes.output_bytes;
        const std::uint32_t out_addr = checked_dma(*job.outputs[i],
                                                   output_bytes, "output");
        const std::uint32_t in_pointer = static_cast<std::uint32_t>(
            in_addr + (static_cast<std::uint64_t>(in_start) / 4u) *
                           input_plane_bytes);
        tasks.push_back(make_copy_task(out_addr, in_pointer, job.h, job.w,
                                       channels, planes.output_bytes,
                                       input_notch));
        in_start += channels;
    }

    ProgramAccess::retain(program, *job.input);
    for (const Buffer* output : job.outputs) {
        ProgramAccess::retain(program, *output);
    }
    for (RawTask& task : tasks) {
        ProgramAccess::append(program, std::move(task));
    }
}

}  // namespace rknpu::arch::rk356x
