#include "fp16_upsample_internal.hpp"

#include "arch/machine.hpp"
#include "program_internal.hpp"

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

void encode_fp16_upsample2x(Program& program, const Buffer& input,
                            const Buffer& output, uint32_t h, uint32_t w,
                            uint32_t c) {
    arch::UpsampleJob job;
    job.input = &input;
    job.output = &output;
    job.h = h;
    job.w = w;
    job.c = c;
    job.scale_h = 2;
    job.scale_w = 2;
    job.mode = arch::UpsampleMode::Nearest;
    architecture_of(program).encode_upsample(program, job);
}

}  // namespace rknpu::detail
