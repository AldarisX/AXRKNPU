#include "fp16_ew_internal.hpp"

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

void encode_elementwise(Program& program, const Buffer& a, const Buffer& b,
                        const Buffer& output, uint32_t h, uint32_t w,
                        uint32_t c, arch::ElementwiseOp op) {
    arch::ElementwiseJob job;
    job.input_a = &a;
    job.input_b = &b;
    job.output = &output;
    job.h = h;
    job.w = w;
    job.c = c;
    job.op = op;
    architecture_of(program).encode_elementwise(program, job);
}

}  // namespace

void encode_fp16_add(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c) {
    encode_elementwise(program, a, b, output, h, w, c, arch::ElementwiseOp::Add);
}

void encode_fp16_mul(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c) {
    encode_elementwise(program, a, b, output, h, w, c, arch::ElementwiseOp::Mul);
}

void encode_fp16_sub(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c) {
    encode_elementwise(program, a, b, output, h, w, c, arch::ElementwiseOp::Sub);
}

void encode_fp16_div(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c) {
    encode_elementwise(program, a, b, output, h, w, c, arch::ElementwiseOp::Div);
}

void encode_fp16_max(Program& program, const Buffer& a, const Buffer& b,
                     const Buffer& output, uint32_t h, uint32_t w,
                     uint32_t c) {
    encode_elementwise(program, a, b, output, h, w, c, arch::ElementwiseOp::Max);
}

}  // namespace rknpu::detail
