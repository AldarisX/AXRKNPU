#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_conv_internal.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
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
            float value = static_cast<float>(mantissa) / 1024.0f;
            value /= 16384.0f;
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

// Unique values; the CPU reference below uses the FP16-rounded values
// actually fed to the NPU.
float unique_value(unsigned index) {
    return index < 1024 ? 0.5f + static_cast<float>(index) / 2048.0f
                        : 1.0f + static_cast<float>(index - 1024) / 1024.0f;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned C, unsigned N,
              unsigned K, unsigned stride, unsigned pad, bool with_bias,
              rknpu::FeatureLayout input_layout = rknpu::FeatureLayout::Compact) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;

    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    const unsigned pixels_aligned = ((Hout * Wout) + 3u) & ~3u;
    const unsigned input_plane = input_layout == rknpu::FeatureLayout::Aligned
        ? ((H * W + 3u) & ~3u) : H * W;

    Device device = Device::open();
    std::vector<float> input_f(H * W * C, 0.0f);
    std::vector<std::uint16_t> input_h(
        static_cast<std::size_t>(C / 4) * input_plane * 4, 0);
    for (unsigned y = 0; y < H; ++y) {
        for (unsigned x = 0; x < W; ++x) {
            for (unsigned c = 0; c < C; ++c) {
                const unsigned logical = ((c * H + y) * W + x);
                const std::uint16_t half = f32_to_f16(unique_value(logical));
                input_f[(y * W + x) * C + c] = f16_to_f32(half);
                const std::size_t native =
                    static_cast<std::size_t>(c / 4) * input_plane * 4 +
                    (static_cast<std::size_t>(y) * W + x) * 4 + (c % 4);
                input_h[native] = half;
            }
        }
    }

    std::vector<float> weight_f(N * C * K * K, 0.0f);
    std::vector<std::uint16_t> weight_native(N * C * K * K, 0);
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned c = 0; c < C; ++c) {
            for (unsigned ky = 0; ky < K; ++ky) {
                for (unsigned kx = 0; kx < K; ++kx) {
                    const unsigned tap = ky * K + kx;
                    const unsigned logical = ((n * C + c) * K + ky) * K + kx;
                    const float value = unique_value(512 + logical) / 1024.0f;
                    const std::uint16_t half = f32_to_f16(value);
                    weight_f[((n * C + c) * K + ky) * K + kx] = f16_to_f32(half);
                    const std::size_t native =
                        ((((static_cast<std::size_t>(n / 8) * (C / 16) +
                            c / 16) * K * K + tap) * 8) * 16) +
                        (n % 8) * 16 + (c % 16);
                    weight_native[native] = half;
                }
            }
        }
    }

    Buffer in = device.allocate(input_h.size() * sizeof(std::uint16_t));
    Buffer w = device.allocate(weight_native.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * pixels_aligned * 4 *
                                 sizeof(std::uint16_t));
    Buffer bias;
    std::vector<float> bias_f(N, 0.0f);
    if (with_bias) {
        for (unsigned n = 0; n < N; ++n) {
            bias_f[n] = 0.5f + static_cast<float>(n) * 0.125f;
        }
        bias = device.allocate(N * sizeof(float));
        bias.write(bias_f.data(), bias_f.size() * sizeof(float));
    }
    in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));
    w.write(weight_native.data(), weight_native.size() * sizeof(std::uint16_t));

    Program program(device);
    rknpu::detail::encode_fp16_conv2d(program, in, w, out, H, W, C, N, K,
                                       stride, pad, pad, pad, pad,
                                       with_bias ? &bias : nullptr,
                                       input_layout);
    program.submit();
    std::vector<std::uint16_t> got_h(static_cast<std::size_t>(N / 4) *
                                     pixels_aligned * 4, 0);
    out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    float max_error = 0.0f;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned oy = 0; oy < Hout; ++oy) {
            for (unsigned ox = 0; ox < Wout; ++ox) {
                float expected = 0.0f;
                for (unsigned c = 0; c < C; ++c) {
                    for (unsigned ky = 0; ky < K; ++ky) {
                        for (unsigned kx = 0; kx < K; ++kx) {
                            const int iy = static_cast<int>(oy * stride + ky) -
                                           static_cast<int>(pad);
                            const int ix = static_cast<int>(ox * stride + kx) -
                                           static_cast<int>(pad);
                            if (iy < 0 || ix < 0 ||
                                iy >= static_cast<int>(H) ||
                                ix >= static_cast<int>(W)) {
                                continue;
                            }
                            expected += input_f[(static_cast<unsigned>(iy) * W +
                                                 static_cast<unsigned>(ix)) * C + c] *
                                        weight_f[((n * C + c) * K + ky) * K + kx];
                        }
                    }
                }
                if (with_bias) expected += bias_f[n];
                const std::size_t out_index =
                    static_cast<std::size_t>(n / 4) * pixels_aligned * 4 +
                    (static_cast<std::size_t>(oy) * Wout + ox) * 4 + (n % 4);
                const float actual = f16_to_f32(got_h[out_index]);
                const float error = std::fabs(actual - expected);
                if (error > max_error) max_error = error;
                if (error > 1e-3f + 1e-3f * std::fabs(expected)) {
                    if (mismatches < 8) {
                        std::printf("%s mismatch n=%u y=%u x=%u: got %g expected %g\n",
                                    name, n, oy, ox, actual, expected);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("%s: %d/%u mismatches, max error %g\n", name, mismatches,
                N * Hout * Wout, max_error);
    return mismatches == 0;
}

}  // namespace

int main() {
    try {
        using rknpu::Device;
        using rknpu::Error;
        Device probe;
        try {
            probe = Device::open();
        } catch (const Error& error) {
            if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
                error.code() == rknpu::ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk356x(probe); skipped) {
            return skipped;
        }
        const bool ok =
            run_case("3x3 s1 p0 5x5 C16 N8", 5, 5, 16, 8, 3, 1, 0, false) &&
            run_case("3x3 s1 p0 5x5 C16 N8 aligned", 5, 5, 16, 8, 3, 1, 0,
                     false, rknpu::FeatureLayout::Aligned) &&
            run_case("3x3 s2 p1 7x7 C16 N8", 7, 7, 16, 8, 3, 2, 1, false) &&
            run_case("3x3 s2 p1 7x7 C16 N8 aligned", 7, 7, 16, 8, 3, 2, 1,
                     false, rknpu::FeatureLayout::Aligned) &&
            run_case("3x3 s1 p0 5x5 C16 N16 bias", 5, 5, 16, 16, 3, 1, 0, true) &&
            run_case("3x3 s1 p1 65x65 C32 N8", 65, 65, 32, 8, 3, 1, 1, false) &&
            run_case("3x3 s1 p1 65x65 C32 N8 aligned", 65, 65, 32, 8, 3, 1, 1,
                     false, rknpu::FeatureLayout::Aligned) &&
            run_case("3x3 s1 p0 5x3 C16 N8 Wout1", 5, 3, 16, 8, 3, 1, 0,
                     false) &&
            run_case("3x3 s1 p0 5x3 C16 N8 Wout1 aligned", 5, 3, 16, 8, 3, 1,
                     0, false, rknpu::FeatureLayout::Aligned) &&
            run_case("3x3 s2 p0 7x3 C16 N8 Wout1", 7, 3, 16, 8, 3, 2, 0,
                     false) &&
            run_case("3x3 s1 p0 5x3 C16 N8 Wout1 bias", 5, 3, 16, 8, 3, 1,
                     0, true);
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 Conv3x3 test failed: %s\n", error.what());
        return 1;
    }
}
