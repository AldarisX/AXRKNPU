#include "rknpu/program.hpp"

#include "arch/machine.hpp"
#include "program_internal.hpp"
#include "access.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace rknpu {

namespace {

using detail::ProgramAccess;
using detail::ProgramState;

struct FeatureDims {
    uint32_t c = 0;
    uint32_t h = 0;
    uint32_t w = 0;
};

arch::Architecture& architecture_of(Program& program) {
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device || !state->device->architecture) {
        throw Error(ErrorCode::InvalidState, "program has no architecture backend");
    }
    return *state->device->architecture;
}

FeatureDims require_feature(const Tensor& tensor, const char* role) {
    if (!tensor.valid()) {
        throw Error(ErrorCode::InvalidState,
                    std::string(role) + " tensor is not valid");
    }
    if (tensor.kind() != TensorKind::Feature) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) +
                        " must be a feature tensor created by create_feature_tensor");
    }
    if (tensor.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) + " feature tensor must be FP16");
    }
    const auto& dims = tensor.info().shape.dims();
    if (dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) + " feature tensor shape must be [C][H][W]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        std::string(role) + " feature dimension is out of range");
        }
    }
    return FeatureDims{static_cast<uint32_t>(dims[0]),
                       static_cast<uint32_t>(dims[1]),
                       static_cast<uint32_t>(dims[2])};
}

void require_shape(const Tensor& tensor, const FeatureDims& expected,
                   const char* role) {
    const FeatureDims actual = require_feature(tensor, role);
    if (actual.c != expected.c || actual.h != expected.h ||
        actual.w != expected.w) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) + " shape does not match the operator result");
    }
}

bool checked_output_dims(uint64_t padded, uint64_t kernel, uint64_t stride,
                         uint64_t* output) {
    if (padded < kernel) return false;
    const uint64_t value = (padded - kernel) / stride + 1;
    if (value > std::numeric_limits<uint32_t>::max()) return false;
    *output = value;
    return true;
}

void encode_pool_public(Program& program, const Tensor& input,
                        const Tensor& output, const MaxPool2dAttrs& attrs,
                        arch::PoolMode mode) {
    const FeatureDims in = require_feature(input, "pool input");
    const FeatureDims out = require_feature(output, "pool output");
    if (attrs.kernel_h == 0 || attrs.kernel_w == 0 || attrs.stride_h == 0 ||
        attrs.stride_w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "pool kernel and stride must be non-zero");
    }
    const uint64_t padded_h = static_cast<uint64_t>(in.h) + attrs.pad_top +
                              attrs.pad_bottom;
    const uint64_t padded_w = static_cast<uint64_t>(in.w) + attrs.pad_left +
                              attrs.pad_right;
    uint64_t hout = 0;
    uint64_t wout = 0;
    if (!checked_output_dims(padded_h, attrs.kernel_h, attrs.stride_h, &hout) ||
        !checked_output_dims(padded_w, attrs.kernel_w, attrs.stride_w, &wout)) {
        throw Error(ErrorCode::InvalidArgument,
                    "pool kernel is larger than the padded input");
    }
    if (out.c != in.c || out.h != hout || out.w != wout) {
        throw Error(ErrorCode::InvalidArgument,
                    "pool output shape does not match the requested geometry");
    }
    arch::Pool2dJob job;
    job.input = &input.buffer();
    job.output = &output.buffer();
    job.h = in.h;
    job.w = in.w;
    job.c = in.c;
    job.kernel_h = attrs.kernel_h;
    job.kernel_w = attrs.kernel_w;
    job.stride_h = attrs.stride_h;
    job.stride_w = attrs.stride_w;
    job.pad_top = attrs.pad_top;
    job.pad_bottom = attrs.pad_bottom;
    job.pad_left = attrs.pad_left;
    job.pad_right = attrs.pad_right;
    job.mode = mode;
    architecture_of(program).encode_pool2d(program, job);
}

void encode_conv_public(Program& program, const Tensor& input,
                        const Buffer& weight, const Buffer* bias,
                        const Tensor& output, const Conv2dAttrs& attrs,
                        const Tensor* residual = nullptr) {
    const FeatureDims in = require_feature(input, "conv input");
    const FeatureDims out = require_feature(output, "conv output");
    if (attrs.kernel == 0 || attrs.stride == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv kernel and stride must be non-zero");
    }
    if (attrs.depthwise && out.c != in.c) {
        throw Error(ErrorCode::InvalidArgument,
                    "depthwise conv output channels must equal input channels");
    }
    const uint64_t padded_h = static_cast<uint64_t>(in.h) + attrs.pad_top +
                             attrs.pad_bottom;
    const uint64_t padded_w = static_cast<uint64_t>(in.w) + attrs.pad_left +
                              attrs.pad_right;
    uint64_t hout = 0;
    uint64_t wout = 0;
    if (!checked_output_dims(padded_h, attrs.kernel, attrs.stride, &hout) ||
        !checked_output_dims(padded_w, attrs.kernel, attrs.stride, &wout)) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv kernel is larger than the padded input");
    }
    if (out.h != hout || out.w != wout) {
        throw Error(ErrorCode::InvalidArgument,
                    "conv output shape does not match the requested geometry");
    }

    arch::Conv2dJob job;
    job.input = &input.buffer();
    job.weight = &weight;
    job.output = &output.buffer();
    job.bias = bias;
    job.h = in.h;
    job.w = in.w;
    job.cin = in.c;
    job.cout = out.c;
    job.kernel = attrs.kernel;
    job.stride = attrs.stride;
    job.pad_top = attrs.pad_top;
    job.pad_bottom = attrs.pad_bottom;
    job.pad_left = attrs.pad_left;
    job.pad_right = attrs.pad_right;
    job.depthwise = attrs.depthwise;
    job.activation = attrs.silu ? arch::Activation::SiLU : arch::Activation::None;
    job.input_layout = FeatureLayout::Aligned;
    job.silu_scaled = attrs.silu_scaled;
    job.silu_scaled_keep = attrs.silu_scaled_keep;
    if (attrs.silu_scaled_keep && !attrs.silu_scaled) {
        throw Error(ErrorCode::InvalidArgument,
                    "silu_scaled_keep requires silu_scaled=true");
    }
    if (attrs.silu_scaled) {
        if (!attrs.silu) {
            throw Error(ErrorCode::InvalidArgument,
                        "scaled SiLU convolution requires silu=true");
        }
        if (residual != nullptr) {
            throw Error(ErrorCode::Unsupported,
                        "scaled SiLU convolution does not support residual Add");
        }
        if (out.c % 16u != 0 || out.c > 8192u || out.h > 8192u ||
            out.w > 8192u) {
            throw Error(ErrorCode::Unsupported,
                        "scaled SiLU convolution requires N%16==0 and N/H/W <= 8192");
        }
    }
    if (residual != nullptr) {
        if (attrs.depthwise) {
            throw Error(ErrorCode::Unsupported,
                        "fused conv residual add does not support depthwise convolution");
        }
        if ((in.c != 8u && in.c % 16u != 0) || out.c % 8u != 0) {
            throw Error(ErrorCode::Unsupported,
                        "fused conv residual add requires C=8/C%16==0 and N%8==0");
        }
        const FeatureDims res = require_feature(*residual, "conv residual");
        if (res.c != out.c || res.h != out.h || res.w != out.w) {
            throw Error(ErrorCode::InvalidArgument,
                        "conv residual must have the same shape as the output");
        }
        job.residual = &residual->buffer();
    }
    architecture_of(program).encode_conv2d(program, job);
}


void encode_conv_compact_c3_public(Program& program, const Buffer& input,
                                   uint32_t h, uint32_t w,
                                   const Buffer& weight, const Buffer* bias,
                                   const Tensor& output,
                                   const Conv2dAttrs& attrs) {
    if (h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 conv dimensions must be non-zero");
    }
    const FeatureDims out = require_feature(output, "compact conv output");
    if (attrs.kernel == 0 || attrs.stride == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 conv kernel and stride must be non-zero");
    }
    if (attrs.depthwise) {
        throw Error(ErrorCode::Unsupported,
                    "compact C=3 conv does not support depthwise");
    }
    if (out.c % 8u != 0) {
        throw Error(ErrorCode::Unsupported,
                    "compact C=3 conv output channels must be a multiple of 8");
    }
    const uint64_t padded_h = static_cast<uint64_t>(h) + attrs.pad_top +
                              attrs.pad_bottom;
    const uint64_t padded_w = static_cast<uint64_t>(w) + attrs.pad_left +
                              attrs.pad_right;
    uint64_t hout = 0;
    uint64_t wout = 0;
    if (!checked_output_dims(padded_h, attrs.kernel, attrs.stride, &hout) ||
        !checked_output_dims(padded_w, attrs.kernel, attrs.stride, &wout)) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 conv kernel is larger than the padded input");
    }
    if (out.h != hout || out.w != wout) {
        throw Error(ErrorCode::InvalidArgument,
                    "compact C=3 conv output shape does not match geometry");
    }
    arch::Conv2dJob job;
    job.input = &input;
    job.weight = &weight;
    job.bias = bias;
    job.output = &output.buffer();
    job.h = h;
    job.w = w;
    job.cin = 3;
    job.cout = out.c;
    job.kernel = attrs.kernel;
    job.stride = attrs.stride;
    job.pad_top = attrs.pad_top;
    job.pad_bottom = attrs.pad_bottom;
    job.pad_left = attrs.pad_left;
    job.pad_right = attrs.pad_right;
    job.depthwise = false;
    job.activation = attrs.silu ? arch::Activation::SiLU : arch::Activation::None;
    job.compact_c3 = true;
    job.silu_scaled = attrs.silu_scaled;
    job.silu_scaled_keep = attrs.silu_scaled_keep;
    if (attrs.silu_scaled_keep && !attrs.silu_scaled) {
        throw Error(ErrorCode::InvalidArgument,
                    "silu_scaled_keep requires silu_scaled=true");
    }
    if (attrs.silu_scaled) {
        if (!attrs.silu) {
            throw Error(ErrorCode::InvalidArgument,
                        "scaled SiLU compact convolution requires silu=true");
        }
        if (out.c % 16u != 0 || out.c > 8192u || out.h > 8192u ||
            out.w > 8192u) {
            throw Error(ErrorCode::Unsupported,
                        "scaled SiLU compact convolution requires N%16==0 and N/H/W <= 8192");
        }
    }
    architecture_of(program).encode_conv2d(program, job);
}

}  // namespace

void Program::conv2d(const Tensor& input, const Buffer& native_weight,
                     const Tensor& output, const Conv2dAttrs& attrs) {
    encode_conv_public(*this, input, native_weight, nullptr, output, attrs);
}

void Program::conv2d_compact_c3(const Buffer& input, uint32_t h, uint32_t w,
                                const Buffer& weight, const Tensor& output,
                                const Conv2dAttrs& attrs) {
    encode_conv_compact_c3_public(*this, input, h, w, weight, nullptr, output,
                                  attrs);
}

void Program::conv2d_compact_c3(const Buffer& input, uint32_t h, uint32_t w,
                                const Buffer& weight, const Buffer& bias,
                                const Tensor& output,
                                const Conv2dAttrs& attrs) {
    encode_conv_compact_c3_public(*this, input, h, w, weight, &bias, output,
                                  attrs);
}

void Program::conv2d(const Tensor& input, const Buffer& native_weight,
                     const Buffer& bias, const Tensor& output,
                     const Conv2dAttrs& attrs) {
    encode_conv_public(*this, input, native_weight, &bias, output, attrs);
}

void Program::conv2d_add(const Tensor& input, const Buffer& native_weight,
                         const Buffer& bias, const Tensor& residual,
                         const Tensor& output, const Conv2dAttrs& attrs) {
    encode_conv_public(*this, input, native_weight, &bias, output, attrs,
                       &residual);
}

void Program::max_pool2d(const Tensor& input, const Tensor& output,
                         const MaxPool2dAttrs& attrs) {
    encode_pool_public(*this, input, output, attrs, arch::PoolMode::Max);
}

void Program::upsample2x(const Tensor& input, const Tensor& output) {
    const FeatureDims in = require_feature(input, "upsample input");
    const FeatureDims out = require_feature(output, "upsample output");
    const uint64_t expected_h = static_cast<uint64_t>(in.h) * 2u;
    const uint64_t expected_w = static_cast<uint64_t>(in.w) * 2u;
    if (expected_h > std::numeric_limits<uint32_t>::max() ||
        expected_w > std::numeric_limits<uint32_t>::max() ||
        out.c != in.c || out.h != expected_h || out.w != expected_w) {
        throw Error(ErrorCode::InvalidArgument,
                    "upsample2x output shape must be [C][2H][2W]");
    }
    arch::UpsampleJob job;
    job.input = &input.buffer();
    job.output = &output.buffer();
    job.h = in.h;
    job.w = in.w;
    job.c = in.c;
    job.scale_h = 2;
    job.scale_w = 2;
    job.mode = arch::UpsampleMode::Nearest;
    architecture_of(*this).encode_upsample(*this, job);
}

void Program::concat(const std::vector<const Tensor*>& inputs,
                     const Tensor& output) {
    if (inputs.empty()) {
        throw Error(ErrorCode::InvalidArgument, "concat requires at least one input");
    }
    const FeatureDims out = require_feature(output, "concat output");
    std::vector<const Buffer*> buffers;
    std::vector<uint32_t> channels;
    uint64_t total = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i] == nullptr) {
            throw Error(ErrorCode::InvalidArgument, "concat input pointer is null");
        }
        const FeatureDims in = require_feature(*inputs[i], "concat input");
        if (in.h != out.h || in.w != out.w) {
            throw Error(ErrorCode::InvalidArgument,
                        "concat inputs must share spatial dimensions");
        }
        total += in.c;
        if (total > std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported, "concat channel count overflows");
        }
        buffers.push_back(&inputs[i]->buffer());
        channels.push_back(in.c);
    }
    if (total != out.c) {
        throw Error(ErrorCode::InvalidArgument,
                    "concat output channels must equal the sum of inputs");
    }
    arch::ConcatJob job;
    job.inputs = std::move(buffers);
    job.input_channels = std::move(channels);
    job.output = &output.buffer();
    job.output_channels = out.c;
    job.h = out.h;
    job.w = out.w;
    job.input_layout = FeatureLayout::Aligned;
    architecture_of(*this).encode_concat(*this, job);
}

void Program::split(const Tensor& input,
                    const std::vector<const Tensor*>& outputs) {
    if (outputs.empty()) {
        throw Error(ErrorCode::InvalidArgument, "split requires at least one output");
    }
    const FeatureDims in = require_feature(input, "split input");
    std::vector<const Buffer*> buffers;
    std::vector<uint32_t> channels;
    uint64_t total = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i] == nullptr) {
            throw Error(ErrorCode::InvalidArgument, "split output pointer is null");
        }
        const FeatureDims out = require_feature(*outputs[i], "split output");
        if (out.h != in.h || out.w != in.w) {
            throw Error(ErrorCode::InvalidArgument,
                        "split outputs must share the input spatial dimensions");
        }
        total += out.c;
        if (total > std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported, "split channel count overflows");
        }
        buffers.push_back(&outputs[i]->buffer());
        channels.push_back(out.c);
    }
    if (total != in.c) {
        throw Error(ErrorCode::InvalidArgument,
                    "split output channels must equal the input channels");
    }
    arch::SplitJob job;
    job.input = &input.buffer();
    job.input_channels = in.c;
    job.outputs = std::move(buffers);
    job.output_channels = std::move(channels);
    job.h = in.h;
    job.w = in.w;
    job.input_layout = FeatureLayout::Aligned;
    architecture_of(*this).encode_split(*this, job);
}

void Program::binary(BinaryOp op, const Tensor& a, const Tensor& b,
                     const Tensor& output) {
    const FeatureDims left = require_feature(a, "elementwise input A");
    const FeatureDims right = require_feature(b, "elementwise input B");
    const FeatureDims out = require_feature(output, "elementwise output");
    if (left.c != right.c || left.h != right.h || left.w != right.w ||
        left.c != out.c || left.h != out.h || left.w != out.w) {
        throw Error(ErrorCode::InvalidArgument,
                    "elementwise inputs and output must have identical shapes");
    }
    arch::ElementwiseOp internal = arch::ElementwiseOp::Add;
    switch (op) {
    case BinaryOp::Add: internal = arch::ElementwiseOp::Add; break;
    case BinaryOp::Sub: internal = arch::ElementwiseOp::Sub; break;
    case BinaryOp::Mul: internal = arch::ElementwiseOp::Mul; break;
    case BinaryOp::Div: internal = arch::ElementwiseOp::Div; break;
    case BinaryOp::Max: internal = arch::ElementwiseOp::Max; break;
    }
    arch::ElementwiseJob job;
    job.input_a = &a.buffer();
    job.input_b = &b.buffer();
    job.output = &output.buffer();
    job.h = left.h;
    job.w = left.w;
    job.c = left.c;
    job.op = internal;
    architecture_of(*this).encode_elementwise(*this, job);
}

void Program::pack_matmul_b_transposed(const Tensor& transposed,
                                        const Buffer& native_b) {
    if (!transposed.valid()) {
        throw Error(ErrorCode::InvalidState, "MatMul B pack tensor is not valid");
    }
    if (transposed.kind() != TensorKind::Contiguous ||
        transposed.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack source must be a contiguous FP16 tensor");
    }
    const auto& dims = transposed.info().shape.dims();
    if (dims.size() != 2) {
        throw Error(ErrorCode::InvalidArgument,
                    "MatMul B pack source shape must be [N][K]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "MatMul B pack dimension is out of range");
        }
    }
    arch::MatMulBPackJob job;
    job.transposed = &transposed.buffer();
    job.native_b = &native_b;
    job.n = static_cast<uint32_t>(dims[0]);
    job.k = static_cast<uint32_t>(dims[1]);
    architecture_of(*this).encode_matmul_b_pack(*this, job);
}

void Program::feature_to_normal(const Tensor& feature, const Tensor& normal) {
    const FeatureDims f = require_feature(feature, "layout feature input");
    if (!normal.valid()) {
        throw Error(ErrorCode::InvalidState, "layout normal tensor is not valid");
    }
    if (normal.kind() != TensorKind::Contiguous ||
        normal.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout normal tensor must be contiguous FP16");
    }
    const auto& dims = normal.info().shape.dims();
    if (dims.size() != 2) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout normal tensor shape must be [T][C]");
    }
    const std::uint64_t t = static_cast<std::uint64_t>(f.h) * f.w;
    if (t > std::numeric_limits<std::uint32_t>::max() ||
        dims[0] <= 0 || static_cast<std::uint64_t>(dims[0]) != t ||
        dims[1] <= 0 || static_cast<std::uint64_t>(dims[1]) != f.c) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout normal shape must match [H*W][C] of the feature");
    }
    arch::LayoutTransformJob job;
    job.feature = &feature.buffer();
    job.normal = &normal.buffer();
    job.c = f.c;
    job.t = static_cast<std::uint32_t>(t);
    job.direction = arch::LayoutTransformDirection::FeatureToNormal;
    architecture_of(*this).encode_layout_transform(*this, job);
}

void Program::transpose_feature(const Tensor& input, const Tensor& output) {
    const FeatureDims in = require_feature(input, "transpose feature input");
    const FeatureDims out = require_feature(output, "transpose feature output");
    const std::uint64_t t = static_cast<std::uint64_t>(in.h) * in.w;
    if (t > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "transpose feature token count is out of range");
    }
    if (out.c != static_cast<std::uint32_t>(t) || out.h != in.c || out.w != 1) {
        throw Error(ErrorCode::InvalidArgument,
                    "transpose feature output shape must be [H*W][C][1]");
    }
    arch::FeatureTransposeJob job;
    job.input = &input.buffer();
    job.output = &output.buffer();
    job.c = in.c;
    job.t = static_cast<std::uint32_t>(t);
    architecture_of(*this).encode_feature_transpose(*this, job);
}

void Program::normal_to_feature(const Tensor& normal, const Tensor& feature) {
    if (!normal.valid()) {
        throw Error(ErrorCode::InvalidState, "layout normal tensor is not valid");
    }
    if (normal.kind() != TensorKind::Contiguous ||
        normal.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout normal tensor must be contiguous FP16");
    }
    const auto& dims = normal.info().shape.dims();
    if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 ||
        static_cast<std::uint64_t>(dims[0]) > std::numeric_limits<std::uint32_t>::max() ||
        static_cast<std::uint64_t>(dims[1]) > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout normal tensor shape must be positive [T][C]");
    }
    const FeatureDims f = require_feature(feature, "layout feature output");
    const std::uint64_t t = static_cast<std::uint64_t>(dims[0]);
    const std::uint64_t c = static_cast<std::uint64_t>(dims[1]);
    if (static_cast<std::uint64_t>(f.c) != c ||
        static_cast<std::uint64_t>(f.h) * f.w != t) {
        throw Error(ErrorCode::InvalidArgument,
                    "layout feature shape must match [C][T] element count");
    }
    arch::LayoutTransformJob job;
    job.feature = &feature.buffer();
    job.normal = &normal.buffer();
    job.c = static_cast<std::uint32_t>(c);
    job.t = static_cast<std::uint32_t>(t);
    job.direction = arch::LayoutTransformDirection::NormalToFeature;
    architecture_of(*this).encode_layout_transform(*this, job);
}

namespace {

std::uint32_t matmul_output_m(const Tensor& output, std::uint32_t* n) {
    const FeatureDims out = require_feature(output, "matmul output");
    if (out.w != 1) {
        throw Error(ErrorCode::InvalidArgument,
                    "matmul output feature must have W=1");
    }
    *n = out.c;
    return out.h;
}

void encode_matmul_public(Program& program, const Tensor& a,
                          const Buffer& native_b, const Tensor& output,
                          bool a_native) {
    std::uint32_t n = 0;
    const std::uint32_t m = matmul_output_m(output, &n);
    arch::MatMulJob job;
    job.weight = &native_b;
    job.output = &output.buffer();
    job.m = m;
    job.n = n;
    job.a_native = a_native;
    if (a_native) {
        const FeatureDims af = require_feature(a, "matmul native A");
        if (af.w != 1 || af.h != m) {
            throw Error(ErrorCode::InvalidArgument,
                        "matmul native A must be [C=K][H=M][W=1]");
        }
        job.input = &a.buffer();
        job.k = af.c;
        job.a_storage_stride = (m + 3u) & ~3u;
    } else {
        if (!a.valid()) {
            throw Error(ErrorCode::InvalidState, "matmul A tensor is not valid");
        }
        if (a.kind() != TensorKind::Contiguous ||
            a.info().dtype != DType::Float16) {
            throw Error(ErrorCode::InvalidArgument,
                        "matmul A must be a contiguous FP16 tensor");
        }
        const auto& dims = a.info().shape.dims();
        if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0 ||
            static_cast<std::uint64_t>(dims[0]) != m ||
            static_cast<std::uint64_t>(dims[1]) >
                std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::InvalidArgument,
                        "matmul A must be a [M][K] matrix matching output H");
        }
        job.input = &a.buffer();
        job.k = static_cast<std::uint32_t>(dims[1]);
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device || !state->device->architecture) {
        throw Error(ErrorCode::InvalidState, "program has no architecture backend");
    }
    state->device->architecture->encode_matmul(program, job);
}

}  // namespace

namespace {

Buffer allocate_feature_temp(Program& program, const FeatureDims& dims) {
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device || !state->device->architecture) {
        throw Error(ErrorCode::InvalidState, "program has no architecture backend");
    }
    const std::size_t bytes = state->device->architecture->feature_storage_bytes(
        dims.c, dims.h, dims.w, FeatureLayout::Aligned);
    Buffer temp = detail::DeviceAccess::allocate(state->device, bytes, 0);
    ProgramAccess::retain(program, temp);
    return temp;
}

}  // namespace

void Program::silu(const Tensor& input, const Tensor& output) {
    const FeatureDims in = require_feature(input, "silu input");
    require_shape(output, in, "silu output");
    if (in.c % 16u != 0) {
        throw Error(ErrorCode::Unsupported, "silu requires C%16==0");
    }
    Buffer temp = allocate_feature_temp(*this, in);
    arch::ActivationJob sigmoid;
    sigmoid.input = &input.buffer();
    sigmoid.output = &temp;
    sigmoid.c = in.c;
    sigmoid.h = in.h;
    sigmoid.w = in.w;
    sigmoid.op = arch::ActivationOp::Sigmoid;
    architecture_of(*this).encode_activation(*this, sigmoid);
    arch::ElementwiseJob mul;
    mul.input_a = &input.buffer();
    mul.input_b = &temp;
    mul.output = &output.buffer();
    mul.c = in.c;
    mul.h = in.h;
    mul.w = in.w;
    mul.op = arch::ElementwiseOp::Mul;
    architecture_of(*this).encode_elementwise(*this, mul);
}

void Program::relu(const Tensor& input, const Tensor& output) {
    const FeatureDims in = require_feature(input, "relu input");
    require_shape(output, in, "relu output");
    if (in.c % 16u != 0) {
        throw Error(ErrorCode::Unsupported, "relu requires C%16==0");
    }
    Buffer zero = allocate_feature_temp(*this, in);
    arch::ElementwiseJob sub;
    sub.input_a = &input.buffer();
    sub.input_b = &input.buffer();
    sub.output = &zero;
    sub.c = in.c;
    sub.h = in.h;
    sub.w = in.w;
    sub.op = arch::ElementwiseOp::Sub;
    architecture_of(*this).encode_elementwise(*this, sub);
    arch::ElementwiseJob maximum;
    maximum.input_a = &input.buffer();
    maximum.input_b = &zero;
    maximum.output = &output.buffer();
    maximum.c = in.c;
    maximum.h = in.h;
    maximum.w = in.w;
    maximum.op = arch::ElementwiseOp::Max;
    architecture_of(*this).encode_elementwise(*this, maximum);
}

void Program::matmul_normal_a(const Tensor& a, const Buffer& native_b,
                              const Tensor& output) {
    encode_matmul_public(*this, a, native_b, output, false);
}

void Program::matmul_native_a(const Tensor& a, const Buffer& native_b,
                              const Tensor& output) {
    encode_matmul_public(*this, a, native_b, output, true);
}

void Program::binary_broadcast(BinaryOp op, const Tensor& a,
                               const Tensor& channel_vector,
                               const Tensor& output) {
    const FeatureDims left = require_feature(a, "broadcast input A");
    const FeatureDims out = require_feature(output, "broadcast output");
    if (!channel_vector.valid()) {
        throw Error(ErrorCode::InvalidState,
                    "broadcast channel vector is not valid");
    }
    if (channel_vector.kind() != TensorKind::Contiguous ||
        channel_vector.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    "broadcast channel vector must be contiguous FP16");
    }
    if (left.c != out.c || left.h != out.h || left.w != out.w) {
        throw Error(ErrorCode::InvalidArgument,
                    "broadcast input A and output must have identical shapes");
    }
    if (channel_vector.element_count() != left.c) {
        throw Error(ErrorCode::InvalidArgument,
                    "broadcast channel vector must contain exactly C elements");
    }
    arch::ElementwiseOp internal = arch::ElementwiseOp::Add;
    switch (op) {
    case BinaryOp::Add: internal = arch::ElementwiseOp::Add; break;
    case BinaryOp::Mul: internal = arch::ElementwiseOp::Mul; break;
    case BinaryOp::Div: internal = arch::ElementwiseOp::Div; break;
    case BinaryOp::Max: internal = arch::ElementwiseOp::Max; break;
    case BinaryOp::Sub:
        throw Error(ErrorCode::Unsupported,
                    "per-channel broadcast subtraction is not implemented");
    }
    arch::ElementwiseJob job;
    job.input_a = &a.buffer();
    job.input_b = &channel_vector.buffer();
    job.output = &output.buffer();
    job.h = left.h;
    job.w = left.w;
    job.c = left.c;
    job.op = internal;
    job.broadcast_b = true;
    architecture_of(*this).encode_elementwise(*this, job);
}

std::uint16_t float32_to_half_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        if (mantissa == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
        std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13);
        if (payload == 0) payload = 1;
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    const int new_exponent = static_cast<int>(exponent) - 127 + 15;
    if (new_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (new_exponent <= 0) {
        if (new_exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - new_exponent;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway ||
            (remainder == halfway && (half_mantissa & 1u) != 0)) {
            ++half_mantissa;
        }
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }
    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (half_mantissa & 1u) != 0)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            if (new_exponent + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            }
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint32_t>(new_exponent + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(new_exponent) << 10) | half_mantissa);
}

void Program::scale(const Tensor& input, float scalar, const Tensor& output) {
    const FeatureDims in = require_feature(input, "scale input");
    require_shape(output, in, "scale output");
    if (in.c % 16u != 0 || in.c > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "scale requires C%16==0 and C<=8192");
    }
    auto state = ProgramAccess::shared_state(*this);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState, "program has no device context");
    }
    const std::uint16_t half = float32_to_half_bits(scalar);
    std::vector<std::uint16_t> values(in.c, half);
    Buffer vector = detail::DeviceAccess::allocate(
        state->device, static_cast<std::size_t>(in.c) * sizeof(std::uint16_t), 0);
    vector.write(values.data(), values.size() * sizeof(std::uint16_t));
    ProgramAccess::retain(*this, vector);
    arch::ElementwiseJob job;
    job.input_a = &input.buffer();
    job.input_b = &vector;
    job.output = &output.buffer();
    job.c = in.c;
    job.h = in.h;
    job.w = in.w;
    job.op = arch::ElementwiseOp::Mul;
    job.broadcast_b = true;
    architecture_of(*this).encode_elementwise(*this, job);
}

void Program::softmax(const Tensor& input, const Tensor& output, float scale) {
    const FeatureDims in = require_feature(input, "softmax input");
    const FeatureDims out = require_feature(output, "softmax output");
    if (in.c != out.c || in.h != out.h || in.w != out.w) {
        throw Error(ErrorCode::InvalidArgument,
                    "softmax input and output shapes must match");
    }
    if (in.w != 1) {
        throw Error(ErrorCode::Unsupported,
                    "softmax currently requires shape [C][H][1]");
    }
    if (!(scale > 0.0f)) {
        throw Error(ErrorCode::InvalidArgument,
                    "softmax scale must be positive");
    }
    arch::SoftmaxJob job;
    job.input = &input.buffer();
    job.output = &output.buffer();
    job.c = in.c;
    job.h = in.h;
    job.scale = scale;
    architecture_of(*this).encode_softmax(*this, job);
}

void Program::sigmoid(const Tensor& input, const Tensor& output) {
    const FeatureDims in = require_feature(input, "sigmoid input");
    const FeatureDims out = require_feature(output, "sigmoid output");
    if (in.c != out.c || in.h != out.h || in.w != out.w) {
        throw Error(ErrorCode::InvalidArgument,
                    "sigmoid input and output shapes must match");
    }
    arch::ActivationJob job;
    job.input = &input.buffer();
    job.output = &output.buffer();
    job.h = in.h;
    job.w = in.w;
    job.c = in.c;
    job.op = arch::ActivationOp::Sigmoid;
    architecture_of(*this).encode_activation(*this, job);
}



}  // namespace rknpu
