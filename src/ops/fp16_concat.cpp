#include "fp16_concat_internal.hpp"

#include "arch/machine.hpp"
#include "program_internal.hpp"

#include <limits>

namespace rknpu::detail {

namespace {

arch::Architecture& architecture_of(Program& program) {
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device || !state->device->architecture) {
        throw Error(ErrorCode::InvalidState, "program has no architecture backend");
    }
    return *state->device->architecture;
}

}  // namespace

void encode_fp16_concat(Program& program,
                        const std::vector<const Buffer*>& inputs,
                        const std::vector<uint32_t>& input_channels,
                        const Buffer& output, uint32_t h, uint32_t w,
                        FeatureLayout input_layout) {
    if (inputs.empty() || inputs.size() != input_channels.size()) {
        throw Error(ErrorCode::InvalidArgument,
                    "concat requires one channel count per input buffer");
    }
    std::uint64_t total = 0;
    for (std::uint32_t channels : input_channels) {
        if (channels == 0) {
            throw Error(ErrorCode::InvalidArgument,
                        "concat input channels must be non-zero");
        }
        total += channels;
        if (total > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported, "concat output is too large");
        }
    }
    arch::ConcatJob job;
    job.inputs = inputs;
    job.input_channels = input_channels;
    job.output = &output;
    job.output_channels = static_cast<std::uint32_t>(total);
    job.h = h;
    job.w = w;
    job.input_layout = input_layout;
    architecture_of(program).encode_concat(program, job);
}

void encode_fp16_split(Program& program, const Buffer& input,
                       uint32_t input_channels,
                       const std::vector<const Buffer*>& outputs,
                       const std::vector<uint32_t>& output_channels,
                       uint32_t h, uint32_t w, FeatureLayout input_layout) {
    if (outputs.empty() || outputs.size() != output_channels.size()) {
        throw Error(ErrorCode::InvalidArgument,
                    "split requires one channel count per output buffer");
    }
    std::uint64_t total = 0;
    for (std::uint32_t channels : output_channels) {
        if (channels == 0) {
            throw Error(ErrorCode::InvalidArgument,
                        "split output channels must be non-zero");
        }
        total += channels;
    }
    if (total != input_channels) {
        throw Error(ErrorCode::InvalidArgument,
                    "split outputs do not sum to the input channel count");
    }
    arch::SplitJob job;
    job.input = &input;
    job.input_channels = input_channels;
    job.outputs = outputs;
    job.output_channels = output_channels;
    job.h = h;
    job.w = w;
    job.input_layout = input_layout;
    architecture_of(program).encode_split(program, job);
}

}  // namespace rknpu::detail
