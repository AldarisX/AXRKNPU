#include "fp16_pool_internal.hpp"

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

void encode_fp16_maxpool2d(Program& program, const Buffer& input,
                           const Buffer& output, uint32_t h, uint32_t w,
                           uint32_t c, uint32_t kernel_h, uint32_t kernel_w,
                           uint32_t stride_h, uint32_t stride_w,
                           uint32_t pad_top, uint32_t pad_bottom,
                           uint32_t pad_left, uint32_t pad_right) {
    arch::Pool2dJob job;
    job.input = &input;
    job.output = &output;
    job.h = h;
    job.w = w;
    job.c = c;
    job.kernel_h = kernel_h;
    job.kernel_w = kernel_w;
    job.stride_h = stride_h;
    job.stride_w = stride_w;
    job.pad_top = pad_top;
    job.pad_bottom = pad_bottom;
    job.pad_left = pad_left;
    job.pad_right = pad_right;
    job.mode = arch::PoolMode::Max;
    architecture_of(program).encode_pool2d(program, job);
}

}  // namespace rknpu::detail
