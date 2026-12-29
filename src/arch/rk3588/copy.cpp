#include "arch/rk3588/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;

void checked_spatial(std::uint32_t h, std::uint32_t w) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 feature copy spatial dimensions must be non-zero");
    }
    if (h > kMaxCopyWidth || w > kMaxCopyWidth) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature copy W/H exceeds the 13-bit cube fields");
    }
}

std::uint32_t checked_channels(std::uint32_t channels, const char* what) {
    if (channels == 0 || channels % 8u != 0 || channels > kMaxCopyChannels) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " requires channel count to be a non-zero multiple "
                        "of 8 and at most 4096");
    }
    return channels;
}

std::uint64_t checked_address(const Buffer& buffer, std::uint64_t offset,
                              std::uint64_t bytes, const char* what) {
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidState,
                    std::string("RK3588 ") + what + " buffer is not valid");
    }
    if (offset > buffer.size_bytes() ||
        bytes > buffer.size_bytes() - offset) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("RK3588 ") + what +
                        " buffer is smaller than its logical feature");
    }
    const std::uint64_t base = BufferAccess::dma_address(buffer);
    if (base == 0 || base > kAddressLimit || offset > kAddressLimit - base ||
        bytes > kAddressLimit - base - offset) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " buffer is outside the 32-bit command window");
    }
    return base + offset;
}

}  // namespace

void append_feature_copy(Program& program, const Buffer& source,
                         std::uint64_t source_offset, const Buffer& destination,
                         std::uint64_t destination_offset, std::uint32_t h,
                         std::uint32_t w, std::uint32_t channels) {
    checked_spatial(h, w);
    if (channels == 0 || channels % 8u != 0 ||
        channels > kMaxCopyChannels) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 feature copy channel count is invalid");
    }
    if (source_offset % 16u != 0 || destination_offset % 16u != 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 feature copy offsets must be 16-byte aligned");
    }
    const std::uint64_t pixels = static_cast<std::uint64_t>(h) * w;
    const std::uint64_t bytes =
        pixels * channels * 2u;
    const std::uint64_t src_addr = checked_address(
        source, source_offset, bytes, "feature copy source");
    const std::uint64_t dst_addr = checked_address(
        destination, destination_offset, bytes, "feature copy destination");

    const std::uint32_t plane_stride = static_cast<std::uint32_t>(pixels * 16u);
    std::vector<std::uint64_t> body;
    body.reserve(72);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };

    // DPU pure bypass copy: BS/BN bypass (0x53), EW bypass (0x383).  The
    // RDMA engine reads the source through MRDMA; ERDMA is disabled (bit 0).
    // FP16 in/out with the FP16 output converter enabled.
    d(0x4004, 14u);
    r(0x5004, 14u);
    d(0x400c, 0x1e5u);
    d(0x4010, 0x48000002u);
    d(0x4014, 0u);
    d(0x4020, static_cast<std::uint32_t>(dst_addr));
    d(0x4024, plane_stride);
    d(0x4030, w - 1u);
    d(0x4034, h - 1u);
    d(0x4038, 0u);
    d(0x403c, ((channels - 1u) << 16) | (channels - 1u));
    d(0x4040, 0x53u);
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 2u);
    d(0x4054, 0u);
    d(0x4058, channels - 1u);
    d(0x405c, ((h - 1u) << 16) | (w - 1u));
    d(0x4060, 0x53u);
    d(0x4064, 0u);
    d(0x4068, 0u);
    d(0x406c, 0u);
    d(0x4070, 0x383u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, 0x10001u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, plane_stride);
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }

    r(0x500c, w - 1u);
    r(0x5010, h - 1u);
    r(0x5014, channels - 1u);
    r(0x5018, static_cast<std::uint32_t>(src_addr));
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 1u);  // ERDMA disabled: pure copy
    r(0x5038, 0u);
    r(0x5040, 0u);
    r(0x5044, 0x17849u);
    r(0x5048, 0u);
    r(0x504c, 0u);
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, 0u);

    ProgramAccess::retain(program, source);
    ProgramAccess::retain(program, destination);

    RawTask task;
    task.body = std::move(body);
    task.op_idx = 2u;
    task.enable_mask = 0x18u;
    task.int_mask = 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = 0x18u;
    ProgramAccess::append(program, std::move(task));
}

void encode_concat(Program& program, const ConcatJob& job) {
    if (job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 concat output buffer is required");
    }
    if (job.inputs.empty() ||
        job.inputs.size() != job.input_channels.size()) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 concat requires one channel count per input");
    }
    checked_spatial(job.h, job.w);
    const std::uint32_t width = job.w;
    const std::uint32_t height = job.h;
    std::uint64_t total_channels = 0;
    for (std::size_t i = 0; i < job.inputs.size(); ++i) {
        if (job.inputs[i] == nullptr) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 concat input buffer is required");
        }
        checked_channels(job.input_channels[i], "concat input");
        total_channels += job.input_channels[i];
    }
    if (total_channels != job.output_channels ||
        total_channels > kMaxCopyChannels) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 concat output channels are unsupported");
    }
    (void)checked_address(*job.output, 0,
                          total_channels * width * height * 2u,
                          "concat output");

    // Inputs write disjoint output channel ranges, so they form one
    // independent parallel group.
    ParallelScope parallel_scope(program);
    std::uint64_t channel_offset = 0;
    for (std::size_t i = 0; i < job.inputs.size(); ++i) {
        const std::uint32_t channels = job.input_channels[i];
        const std::uint64_t destination_offset =
            channel_offset * width * height * 2u;
        append_feature_copy(program, *job.inputs[i], 0, *job.output,
                            destination_offset, height, width, channels);
        channel_offset += channels;
    }
}

void encode_split(Program& program, const SplitJob& job) {
    if (job.input == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 split input buffer is required");
    }
    if (job.outputs.empty() ||
        job.outputs.size() != job.output_channels.size()) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 split requires one channel count per output");
    }
    checked_spatial(job.h, job.w);
    const std::uint32_t width = job.w;
    const std::uint32_t height = job.h;
    std::uint64_t total_channels = 0;
    for (std::size_t i = 0; i < job.outputs.size(); ++i) {
        if (job.outputs[i] == nullptr) {
            throw Error(ErrorCode::InvalidArgument,
                        "RK3588 split output buffer is required");
        }
        checked_channels(job.output_channels[i], "split output");
        total_channels += job.output_channels[i];
    }
    if (total_channels != job.input_channels ||
        total_channels > kMaxCopyChannels) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 split input channels are unsupported");
    }
    (void)checked_address(*job.input, 0,
                          total_channels * width * height * 2u,
                          "split input");

    // Outputs read disjoint input channel ranges, so they form one
    // independent parallel group.
    ParallelScope parallel_scope(program);
    std::uint64_t channel_offset = 0;
    for (std::size_t i = 0; i < job.outputs.size(); ++i) {
        const std::uint32_t channels = job.output_channels[i];
        const std::uint64_t source_offset =
            channel_offset * width * height * 2u;
        append_feature_copy(program, *job.input, source_offset,
                            *job.outputs[i], 0, height, width, channels);
        channel_offset += channels;
    }
}

}  // namespace rknpu::arch::rk3588
