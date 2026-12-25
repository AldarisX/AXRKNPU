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
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned N,
              unsigned K, unsigned stride, unsigned pad, bool with_bias = false,
              bool with_silu = false) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::MaxPool2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;

    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    Device device = Device::open();
    std::vector<float> input(static_cast<std::size_t>(3) * H * W);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>((static_cast<int>(i * 13u % 37u) - 18)) / 32.0f;
    }
    std::vector<float> weight(static_cast<std::size_t>(N) * 3 * K * K);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<float>((static_cast<int>(i * 7u % 23u) - 11)) / 64.0f;
    }
    std::vector<float> bias(static_cast<std::size_t>(N));
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>((static_cast<int>(i * 5u % 17u) - 8)) / 32.0f;
    }
    const std::vector<std::uint16_t> input_h =
        device.pack_compact_c3_nchw_fp16(input, H, W);
    const std::vector<std::uint16_t> weight_h =
        device.pack_conv_weight_c3_fp16(weight, N, K);
    Buffer input_buf = device.allocate(input_h.size() * 2);
    input_buf.write(input_h.data(), input_h.size() * 2);
    Buffer weight_buf = device.allocate(weight_h.size() * 2);
    weight_buf.write(weight_h.data(), weight_h.size() * 2);
    Buffer bias_buf;
    if (with_bias) {
        bias_buf = device.allocate(bias.size() * sizeof(float));
        bias_buf.write(bias.data(), bias.size() * sizeof(float));
    }
    Tensor out = device.create_feature_tensor(Shape({N, Hout, Wout}));
    Program program(device);
    rknpu::Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = with_silu;
    if (with_bias) {
        program.conv2d_compact_c3(input_buf, H, W, weight_buf, bias_buf, out,
                                  attrs);
    } else {
        program.conv2d_compact_c3(input_buf, H, W, weight_buf, out, attrs);
    }
    program.submit();
    const std::vector<float> got = device.read_feature(out);

    std::vector<float> input_f(input.size()), weight_f(weight.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        input_f[i] = f16_to_f32(f32_to_f16(input[i]));
    }
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight_f[i] = f16_to_f32(f32_to_f16(weight[i]));
    }
    std::size_t mismatches = 0;
    double max_error = 0.0;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned oy = 0; oy < Hout; ++oy) {
            for (unsigned ox = 0; ox < Wout; ++ox) {
                double expected = 0.0;
                for (unsigned ky = 0; ky < K; ++ky) {
                    for (unsigned kx = 0; kx < K; ++kx) {
                        const int iy = static_cast<int>(oy * stride + ky) -
                                       static_cast<int>(pad);
                        const int ix = static_cast<int>(ox * stride + kx) -
                                       static_cast<int>(pad);
                        if (iy < 0 || ix < 0 ||
                            iy >= static_cast<int>(H) || ix >= static_cast<int>(W)) {
                            continue;
                        }
                        for (unsigned c = 0; c < 3; ++c) {
                            expected += static_cast<double>(
                                            input_f[(c * H + static_cast<unsigned>(iy)) * W +
                                                    static_cast<unsigned>(ix)]) *
                                        weight_f[((static_cast<std::size_t>(n) * 3 + c) * K * K) +
                                                 ky * K + kx];
                        }
                    }
                }
                if (with_bias) {
                    expected += bias[n];
                }
                if (with_silu) {
                    expected = expected / (1.0 + std::exp(-expected));
                }
                const double actual = got[(static_cast<std::size_t>(n) * Hout + oy) * Wout + ox];
                const double error = std::fabs(actual - expected);
                if (error > max_error) max_error = error;
                const double tolerance = with_silu
                    ? (5e-3 + 2e-3 * std::fabs(expected))
                    : (2e-3 + 2e-3 * std::fabs(expected));
                if (error > tolerance) {
                    if (mismatches < 6) {
                        std::printf("%s mismatch n=%u y=%u x=%u: got %g expected %g\n",
                                    name, n, oy, ox, actual, expected);
                    }
                    ++mismatches;
                }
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
        ok = run_case("C3 compact K1 20x5 N8", 20, 5, 8, 1, 1, 0) && ok;
        ok = run_case("C3 compact K1 20x20 N8", 20, 20, 8, 1, 1, 0) && ok;
        ok = run_case("C3 compact K3 s2 p1 20x20 N8", 20, 20, 8, 3, 2, 1) && ok;
        ok = run_case("C3 compact K3 s1 p0 8x8 N16", 8, 8, 16, 3, 1, 0) && ok;
        ok = run_case("C3 compact K3 Wout1 5x3 N8", 5, 3, 8, 3, 1, 0) && ok;
        ok = run_case("C3 compact K3 s2 p1 320x128 N8", 320, 128, 8, 3, 2, 1) && ok;
        ok = run_case("C3 compact K3 s2 p1 20x20 N8 bias", 20, 20, 8, 3, 2, 1,
                      true, false) && ok;
        ok = run_case("C3 compact K3 s2 p1 20x20 N8 bias+silu", 20, 20, 8, 3, 2,
                      1, true, true) && ok;
        ok = run_case("C3 compact K3 s1 p0 8x8 N16 silu", 8, 8, 16, 3, 1, 0,
                      false, true) && ok;
        {
            using rknpu::Buffer;
            using rknpu::Conv2dAttrs;
            using rknpu::Program;
            using rknpu::Shape;
            using rknpu::Tensor;
            Device device = Device::open();
            Buffer input_buf = device.allocate(8 * 24 * 2);
            Buffer weight_buf = device.allocate(8 * 4 * 3 * 3 * 2);
            Tensor out8 = device.create_feature_tensor(Shape({8, 6, 6}));
            Tensor out4 = device.create_feature_tensor(Shape({4, 6, 6}));
            Conv2dAttrs base;
            base.kernel = 3;
            base.stride = 1;
            auto rejected = [&](ErrorCode code, auto fn) {
                try {
                    fn();
                } catch (const Error& error) {
                    return error.code() == code;
                }
                return false;
            };
            ok = rejected(ErrorCode::Unsupported, [&] {
                     Conv2dAttrs attrs = base;
                     attrs.depthwise = true;
                     Program p(device);
                     p.conv2d_compact_c3(input_buf, 8, 8, weight_buf, out8, attrs);
                 }) && ok;
            ok = rejected(ErrorCode::Unsupported, [&] {
                     Program p(device);
                     p.conv2d_compact_c3(input_buf, 8, 8, weight_buf, out4, base);
                 }) && ok;
            Buffer tiny = device.allocate(16);  // driver rounds to one page
            Tensor out_hi = device.create_feature_tensor(Shape({8, 62, 62}));
            ok = rejected(ErrorCode::InvalidArgument, [&] {
                     Program p(device);
                     p.conv2d_compact_c3(tiny, 64, 64, weight_buf, out_hi, base);
                 }) && ok;
        }
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 C3 compact conv test failed: %s\n", error.what());
        return 1;
    }
}
