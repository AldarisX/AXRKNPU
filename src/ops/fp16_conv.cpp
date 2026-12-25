#include "fp16_conv_internal.hpp"

#include "arch/machine.hpp"
#include "program_internal.hpp"

#include <stdexcept>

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

void encode_fp16_conv2d(Program& program, const Buffer& input,
                        const Buffer& native_weight, const Buffer& output,
                        uint32_t h, uint32_t w, uint32_t c, uint32_t n,
                        uint32_t kernel, uint32_t stride, uint32_t pad_top,
                        uint32_t pad_bottom, uint32_t pad_left,
                        uint32_t pad_right, const Buffer* bias,
                        FeatureLayout input_layout) {
    arch::Conv2dJob job;
    job.input = &input;
    job.weight = &native_weight;
    job.output = &output;
    job.bias = bias;
    job.h = h;
    job.w = w;
    job.cin = c;
    job.cout = n;
    job.kernel = kernel;
    job.stride = stride;
    job.pad_top = pad_top;
    job.pad_bottom = pad_bottom;
    job.pad_left = pad_left;
    job.pad_right = pad_right;
    job.depthwise = false;
    job.input_layout = input_layout;
    architecture_of(program).encode_conv2d(program, job);
}

void encode_fp16_depthwise_conv2d(Program& program, const Buffer& input,
                                  const Buffer& native_weight,
                                  const Buffer& output, uint32_t h, uint32_t w,
                                  uint32_t c, uint32_t kernel, uint32_t stride,
                                  uint32_t pad_top, uint32_t pad_bottom,
                                  uint32_t pad_left, uint32_t pad_right,
                                  const Buffer* bias,
                                  FeatureLayout input_layout) {
    arch::Conv2dJob job;
    job.input = &input;
    job.weight = &native_weight;
    job.output = &output;
    job.bias = bias;
    job.h = h;
    job.w = w;
    job.cin = c;
    job.cout = c;
    job.kernel = kernel;
    job.stride = stride;
    job.pad_top = pad_top;
    job.pad_bottom = pad_bottom;
    job.pad_left = pad_left;
    job.pad_right = pad_right;
    job.depthwise = true;
    job.input_layout = input_layout;
    architecture_of(program).encode_conv2d(program, job);
}

void encode_fp16_conv2d_silu(Program& program, const Buffer& input,
                             const Buffer& native_weight, const Buffer& output,
                             uint32_t h, uint32_t w, uint32_t c, uint32_t n,
                             uint32_t kernel, uint32_t stride, uint32_t pad_top,
                             uint32_t pad_bottom, uint32_t pad_left,
                             uint32_t pad_right, const Buffer* bias,
                        FeatureLayout input_layout) {
    arch::Conv2dJob job;
    job.input = &input;
    job.weight = &native_weight;
    job.output = &output;
    job.bias = bias;
    job.h = h;
    job.w = w;
    job.cin = c;
    job.cout = n;
    job.kernel = kernel;
    job.stride = stride;
    job.pad_top = pad_top;
    job.pad_bottom = pad_bottom;
    job.pad_left = pad_left;
    job.pad_right = pad_right;
    job.depthwise = false;
    job.activation = arch::Activation::SiLU;
    job.input_layout = input_layout;
    architecture_of(program).encode_conv2d(program, job);
}

void encode_fp16_depthwise_conv2d_silu(Program& program, const Buffer& input,
                                       const Buffer& native_weight,
                                       const Buffer& output, uint32_t h,
                                       uint32_t w, uint32_t c, uint32_t kernel,
                                       uint32_t stride, uint32_t pad_top,
                                       uint32_t pad_bottom, uint32_t pad_left,
                                       uint32_t pad_right, const Buffer* bias,
                        FeatureLayout input_layout) {
    arch::Conv2dJob job;
    job.input = &input;
    job.weight = &native_weight;
    job.output = &output;
    job.bias = bias;
    job.h = h;
    job.w = w;
    job.cin = c;
    job.cout = c;
    job.kernel = kernel;
    job.stride = stride;
    job.pad_top = pad_top;
    job.pad_bottom = pad_bottom;
    job.pad_left = pad_left;
    job.pad_right = pad_right;
    job.depthwise = true;
    job.activation = arch::Activation::SiLU;
    job.input_layout = input_layout;
    architecture_of(program).encode_conv2d(program, job);
}

}  // namespace rknpu::detail
