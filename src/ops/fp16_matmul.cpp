#include "fp16_matmul_internal.hpp"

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

void encode_fp16_matmul(Program& program, const Buffer& input,
                        const Buffer& native_weight, const Buffer& output,
                        uint32_t m, uint32_t k, uint32_t n, bool a_native) {
    arch::MatMulJob job;
    job.input = &input;
    job.weight = &native_weight;
    job.output = &output;
    job.m = m;
    job.k = k;
    job.n = n;
    job.a_native = a_native;
    architecture_of(program).encode_matmul(program, job);
}

}  // namespace rknpu::detail
