#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

float sample(unsigned index) {
    return 0.125f + static_cast<float>((index * 37u + 11u) % 64u) / 32.0f;
}

template <typename Fn>
bool expect_error(rknpu::ErrorCode code, Fn&& fn) {
    try {
        fn();
    } catch (const rknpu::Error& error) {
        return error.code() == code;
    }
    return false;
}

bool check_close(const std::vector<float>& got, const std::vector<float>& expected,
                 float abs_tol, float rel_tol, const char* what) {
    if (got.size() != expected.size()) {
        std::printf("%s: size mismatch (%zu vs %zu)\n", what, got.size(),
                    expected.size());
        return false;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - expected[i]);
        if (!(diff <= abs_tol + rel_tol * std::fabs(expected[i]))) {
            std::printf("%s: mismatch at %zu (got %g expected %g)\n", what, i,
                        got[i], expected[i]);
            return false;
        }
    }
    return true;
}

bool run_case(rknpu::Device& device, const char* name, unsigned C, unsigned N,
              unsigned H, unsigned W, unsigned K, unsigned stride, unsigned pad,
              bool silu) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    std::vector<float> input(static_cast<std::size_t>(C) * H * W);
    std::vector<float> weight(static_cast<std::size_t>(N) * C * K * K);
    std::vector<float> bias(N);
    std::vector<float> residual(static_cast<std::size_t>(N) * Hout * Wout);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (sample(static_cast<unsigned>(i)) - 0.75f) * 0.5f;
    for (std::size_t i = 0; i < weight.size(); ++i)
        weight[i] = (sample(static_cast<unsigned>(i + 5u)) - 0.75f) * 0.25f;
    for (std::size_t i = 0; i < residual.size(); ++i)
        residual[i] = 0.25f * std::sin(static_cast<float>(i) * 0.37f);
    for (unsigned i = 0; i < N; ++i)
        bias[i] = 0.1f * (static_cast<float>(i % 9u) - 4.0f);

    const std::vector<std::uint16_t> packed =
        device.pack_conv_weight_fp16(weight, N, C, K);
    Buffer weight_buf = device.allocate(packed.size() * sizeof(std::uint16_t));
    weight_buf.write(packed.data(), packed.size() * sizeof(std::uint16_t));
    Buffer bias_buf = device.allocate(bias.size() * sizeof(float));
    bias_buf.write(bias.data(), bias.size() * sizeof(float));

    Tensor in = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor ref = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor expect = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor res = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    device.write_feature(in, input);
    device.write_feature(res, residual);
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = silu;
    {
        Program program(device);
        program.conv2d(in, weight_buf, bias_buf, ref, attrs);
        program.submit();
        Program add(device);
        add.binary(rknpu::BinaryOp::Add, ref, res, expect);
        add.submit();
    }
    {
        Program program(device);
        program.conv2d_add(in, weight_buf, bias_buf, res, out, attrs);
        program.submit();
    }
    return check_close(device.read_feature(out), device.read_feature(expect),
                       1.5e-3f, 1e-3f, name);
}

}  // namespace

int main() {
    try {
        rknpu::Device device;
        try {
            device = rknpu::Device::open();
        } catch (const rknpu::Error& error) {
            if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
                error.code() == rknpu::ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk356x(device); skipped) {
            return skipped;
        }
        bool ok = true;
        ok = run_case(device, "conv2d_add dense silu", 16, 16, 8, 8, 3, 1, 1, true) && ok;
        ok = run_case(device, "conv2d_add dense no-silu", 16, 16, 8, 8, 3, 1, 1, false) && ok;
        ok = run_case(device, "conv2d_add low-channel C8 silu", 8, 16, 8, 8, 3, 1, 1, true) && ok;
        ok = run_case(device, "conv2d_add unaligned no-silu", 16, 16, 5, 5, 3, 1, 1, false) && ok;
        ok = run_case(device, "conv2d_add banded no-silu", 32, 16, 64, 64, 3, 1, 1, false) && ok;
        ok = run_case(device, "conv2d_add banded silu", 32, 16, 64, 64, 3, 1, 1, true) && ok;

        // SiLU residual fusion currently requires H*W to be a multiple of 4.
        {
            using rknpu::Conv2dAttrs;
            using rknpu::Program;
            using rknpu::Shape;
            using rknpu::Tensor;
            const unsigned C = 16, N = 16, H = 5, W = 5, K = 3, pad = 1;
            const unsigned Hout = H + 2 * pad - K + 1;
            const unsigned Wout = W + 2 * pad - K + 1;
            Tensor in = device.create_feature_tensor(
                Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
            Tensor out = device.create_feature_tensor(
                Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
            Tensor res = device.create_feature_tensor(
                Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
            std::vector<float> weight(static_cast<std::size_t>(N) * C * K * K, 0.01f);
            const std::vector<std::uint16_t> packed =
                device.pack_conv_weight_fp16(weight, N, C, K);
            rknpu::Buffer weight_buf = device.allocate(packed.size() * sizeof(std::uint16_t));
            weight_buf.write(packed.data(), packed.size() * sizeof(std::uint16_t));
            rknpu::Buffer bias_buf = device.allocate(N * sizeof(float));
            std::vector<float> bias(N, 0.0f);
            bias_buf.write(bias.data(), bias.size() * sizeof(float));
            Conv2dAttrs attrs;
            attrs.kernel = K;
            attrs.stride = 1;
            attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
            attrs.silu = true;
            if (!expect_error(rknpu::ErrorCode::Unsupported, [&] {
                    Program program(device);
                    program.conv2d_add(in, weight_buf, bias_buf, res, out, attrs);
                })) {
                std::printf("unaligned SiLU conv2d_add was not rejected\n");
                ok = false;
            }
            // Depthwise residual add is rejected.
            Tensor dw_in = device.create_feature_tensor(
                Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
            Tensor dw_out = device.create_feature_tensor(
                Shape({static_cast<int>(C), static_cast<int>(Hout), static_cast<int>(Wout)}));
            Tensor dw_res = device.create_feature_tensor(
                Shape({static_cast<int>(C), static_cast<int>(Hout), static_cast<int>(Wout)}));
            std::vector<float> dw_weight(static_cast<std::size_t>(C) * K * K, 0.01f);
            const std::vector<std::uint16_t> dw_packed =
                device.pack_depthwise_weight_fp16(dw_weight, C, K);
            rknpu::Buffer dw_weight_buf =
                device.allocate(dw_packed.size() * sizeof(std::uint16_t));
            dw_weight_buf.write(dw_packed.data(), dw_packed.size() * sizeof(std::uint16_t));
            rknpu::Buffer dw_bias_buf = device.allocate(C * sizeof(float));
            std::vector<float> dw_bias(C, 0.0f);
            dw_bias_buf.write(dw_bias.data(), dw_bias.size() * sizeof(float));
            Conv2dAttrs dw_attrs = attrs;
            dw_attrs.depthwise = true;
            dw_attrs.silu = false;
            if (!expect_error(rknpu::ErrorCode::Unsupported, [&] {
                    Program program(device);
                    program.conv2d_add(dw_in, dw_weight_buf, dw_bias_buf, dw_res,
                                       dw_out, dw_attrs);
                })) {
                std::printf("depthwise conv2d_add was not rejected\n");
                ok = false;
            }
        }
        if (!ok) return 1;
        std::printf("conv2d_add: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "conv2d_add test failed: %s\n", error.what());
        return 1;
    }
}
