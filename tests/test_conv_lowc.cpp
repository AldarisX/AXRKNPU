#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

std::uint16_t f32_to_f16(float value) {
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

float f16_to_f32(std::uint16_t half) {
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    const std::uint32_t exponent = (half >> 10) & 0x1fu;
    const std::uint32_t mantissa = half & 0x03ffu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            float value = static_cast<float>(mantissa) / 1024.0f / 16384.0f;
            return sign ? -value : value;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned C, unsigned N,
              unsigned K, unsigned stride, unsigned pad, bool with_bias,
              bool with_silu) {
    using rknpu::Conv2dAttrs;
    using rknpu::Device;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    Device device = Device::open();
    Tensor input = device.create_feature_tensor(Shape({static_cast<int>(C),
                                                        static_cast<int>(H),
                                                        static_cast<int>(W)}));
    Tensor output = device.create_feature_tensor(Shape({static_cast<int>(N),
                                                         static_cast<int>(Hout),
                                                         static_cast<int>(Wout)}));
    std::vector<float> host_input(static_cast<std::size_t>(C) * H * W);
    for (std::size_t i = 0; i < host_input.size(); ++i) {
        host_input[i] = static_cast<float>(static_cast<int>((i * 13u) % 37u) - 18) / 8.0f;
    }
    device.write_feature(input, host_input);
    std::vector<float> host_weight(static_cast<std::size_t>(N) * C * K * K);
    for (std::size_t i = 0; i < host_weight.size(); ++i) {
        host_weight[i] = static_cast<float>(static_cast<int>((i * 7u) % 23u) - 11) / 32.0f;
    }
    std::vector<std::uint16_t> packed = device.pack_conv_weight_fp16(host_weight, N, C, K);
    rknpu::Buffer weight_buf = device.allocate(packed.size() * 2);
    weight_buf.write(packed.data(), packed.size() * 2);
    std::vector<float> bias(N);
    for (unsigned i = 0; i < N; ++i) {
        bias[i] = static_cast<float>(static_cast<int>(i % 9u) - 4) / 8.0f;
    }
    rknpu::Buffer bias_buf;
    if (with_bias) {
        bias_buf = device.allocate(N * sizeof(float));
        bias_buf.write(bias.data(), bias.size() * sizeof(float));
    }
    Program program(device);
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = with_silu;
    if (with_bias) {
        program.conv2d(input, weight_buf, bias_buf, output, attrs);
    } else {
        program.conv2d(input, weight_buf, output, attrs);
    }
    program.submit();
    const std::vector<float> got = device.read_feature(output);

    std::vector<float> in_f(host_input.size()), weight_f(host_weight.size());
    for (std::size_t i = 0; i < host_input.size(); ++i) {
        in_f[i] = f16_to_f32(f32_to_f16(host_input[i]));
    }
    for (std::size_t i = 0; i < host_weight.size(); ++i) {
        weight_f[i] = f16_to_f32(f32_to_f16(host_weight[i]));
    }
    std::size_t mismatches = 0;
    double max_error = 0.0;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned y = 0; y < Hout; ++y) {
            for (unsigned x = 0; x < Wout; ++x) {
                double sum = 0.0;
                for (unsigned ky = 0; ky < K; ++ky) {
                    for (unsigned kx = 0; kx < K; ++kx) {
                        const int iy = static_cast<int>(y * stride + ky) - static_cast<int>(pad);
                        const int ix = static_cast<int>(x * stride + kx) - static_cast<int>(pad);
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                            ix >= static_cast<int>(W)) {
                            continue;
                        }
                        for (unsigned c = 0; c < C; ++c) {
                            sum += in_f[(c * H + static_cast<unsigned>(iy)) * W +
                                        static_cast<unsigned>(ix)] *
                                   weight_f[((n * C + c) * K + ky) * K + kx];
                        }
                    }
                }
                if (with_bias) sum += bias[n];
                if (with_silu) sum = sum / (1.0 + std::exp(-sum));
                const double actual = got[(static_cast<std::size_t>(n) * Hout + y) * Wout + x];
                const double error = std::fabs(actual - sum);
                if (error > max_error) max_error = error;
                const double tolerance = with_silu
                    ? (5e-3 + 2e-3 * std::fabs(sum))
                    : (2e-3 + 2e-3 * std::fabs(sum));
                if (error > tolerance) ++mismatches;
            }
        }
    }
    std::printf("%s: %zu/%u mismatches, max error %g\n", name, mismatches,
                N * Hout * Wout, max_error);
    return mismatches == 0;
}

}  // namespace

int main() {
    try {
        using rknpu::Device;
        using rknpu::Error;
        using rknpu::ErrorCode;
        Device probe;
        try {
            probe = Device::open();
        } catch (const Error& error) {
            if (error.code() == ErrorCode::DeviceNotFound ||
                error.code() == ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk356x(probe); skipped) {
            return skipped;
        }
        bool ok = true;
        ok = run_case("C8 N16 K3", 8, 8, 8, 16, 3, 1, 0, false, false) && ok;
        ok = run_case("C8 N16 K3 bias", 8, 8, 8, 16, 3, 1, 0, true, false) && ok;
        ok = run_case("C8 N16 K3 bias+silu", 8, 8, 8, 16, 3, 1, 0, true, true) && ok;
        ok = run_case("C8 N8 K3", 8, 8, 8, 8, 3, 1, 0, false, false) && ok;
        ok = run_case("C16 N4 K1", 8, 8, 16, 4, 1, 1, 0, false, false) && ok;
        ok = run_case("C16 N4 K1 bias", 8, 8, 16, 4, 1, 1, 0, true, false) && ok;
        ok = run_case("C32 N4 K1 bias", 8, 8, 32, 4, 1, 1, 0, true, false) && ok;
        ok = run_case("C8 N4 K3 bias+silu", 8, 8, 8, 4, 3, 1, 0, true, true) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Low-channel conv test failed: %s\n", error.what());
        return 1;
    }
}
