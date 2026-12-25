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

float input_value(unsigned index) {
    return 0.5f + static_cast<float>(index % 8u) * 0.0625f;
}

float weight_value(unsigned index) {
    return (static_cast<int>(index % 11u) - 5) * 0.00025f;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned C, unsigned N,
              unsigned K, unsigned stride, unsigned pad, bool depthwise,
              bool with_bias, bool with_silu) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;

    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    const unsigned pixels_aligned = ((Hout * Wout) + 3u) & ~3u;

    Device device = Device::open();
    std::vector<float> input_f(H * W * C, 0.0f);
    std::vector<std::uint16_t> input_h(H * W * C, 0);
    for (unsigned y = 0; y < H; ++y) {
        for (unsigned x = 0; x < W; ++x) {
            for (unsigned c = 0; c < C; ++c) {
                const unsigned logical = (c * H + y) * W + x;
                const float value = input_value(logical);
                input_f[(y * W + x) * C + c] = value;
                const std::uint16_t half = f32_to_f16(value);
                const std::size_t native =
                    static_cast<std::size_t>(c / 4) * H * W * 4 +
                    static_cast<std::size_t>(y) * W * 4 +
                    static_cast<std::size_t>(x) * 4 + (c % 4);
                input_h[native] = half;
            }
        }
    }

    const unsigned weight_count =
        depthwise ? C * K * K : N * C * K * K;
    std::vector<float> weight_f(weight_count, 0.0f);
    std::vector<std::uint16_t> weight_native(weight_count, 0);
    for (unsigned n = 0; n < N; ++n) {
        const unsigned effective_n = depthwise ? 0u : n;
        for (unsigned c = 0; c < C; ++c) {
            for (unsigned ky = 0; ky < K; ++ky) {
                for (unsigned kx = 0; kx < K; ++kx) {
                    const unsigned tap = ky * K + kx;
                    const unsigned logical = depthwise
                        ? c * K * K + tap
                        : ((n * C + c) * K + ky) * K + kx;
                    const float value = weight_value(logical);
                    weight_f[logical] = value;
                    const std::uint16_t half = f32_to_f16(value);
                    if (depthwise) {
                        const std::size_t native =
                            (static_cast<std::size_t>(c / 16) * K * K + tap) *
                                16 + (c % 16);
                        weight_native[native] = half;
                    } else {
                        const std::size_t native =
                            ((((static_cast<std::size_t>(n / 8) * (C / 16) +
                                c / 16) * K * K + tap) * 8) * 16) +
                            (n % 8) * 16 + (c % 16);
                        weight_native[native] = half;
                    }
                    (void)effective_n;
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
            bias_f[n] = 0.1f + static_cast<float>(n % 5u) * 0.05f;
        }
        bias = device.allocate(N * sizeof(float));
        bias.write(bias_f.data(), bias_f.size() * sizeof(float));
    }
    in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));
    w.write(weight_native.data(), weight_native.size() * sizeof(std::uint16_t));

    Program program(device);
    const Buffer* bias_ptr = with_bias ? &bias : nullptr;
    if (depthwise && with_silu) {
        rknpu::detail::encode_fp16_depthwise_conv2d_silu(
            program, in, w, out, H, W, C, K, stride, pad, pad, pad, pad, bias_ptr);
    } else if (depthwise) {
        rknpu::detail::encode_fp16_depthwise_conv2d(
            program, in, w, out, H, W, C, K, stride, pad, pad, pad, pad, bias_ptr);
    } else if (with_silu) {
        rknpu::detail::encode_fp16_conv2d_silu(
            program, in, w, out, H, W, C, N, K, stride, pad, pad, pad, pad, bias_ptr);
    } else {
        rknpu::detail::encode_fp16_conv2d(
            program, in, w, out, H, W, C, N, K, stride, pad, pad, pad, pad, bias_ptr);
    }
    program.submit();
    std::vector<std::uint16_t> got_h(static_cast<std::size_t>(N / 4) *
                                     pixels_aligned * 4, 0);
    out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    float max_error = 0.0f;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned oy = 0; oy < Hout; ++oy) {
            for (unsigned ox = 0; ox < Wout; ++ox) {
                float conv = 0.0f;
                if (depthwise) {
                    for (unsigned ky = 0; ky < K; ++ky) {
                        for (unsigned kx = 0; kx < K; ++kx) {
                            const int iy = static_cast<int>(oy * stride + ky) -
                                           static_cast<int>(pad);
                            const int ix = static_cast<int>(ox * stride + kx) -
                                           static_cast<int>(pad);
                            if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                                ix >= static_cast<int>(W)) {
                                continue;
                            }
                            conv += input_f[(static_cast<unsigned>(iy) * W +
                                             static_cast<unsigned>(ix)) * C + n] *
                                    weight_f[n * K * K + ky * K + kx];
                        }
                    }
                } else {
                    for (unsigned c = 0; c < C; ++c) {
                        for (unsigned ky = 0; ky < K; ++ky) {
                            for (unsigned kx = 0; kx < K; ++kx) {
                                const int iy = static_cast<int>(oy * stride + ky) -
                                               static_cast<int>(pad);
                                const int ix = static_cast<int>(ox * stride + kx) -
                                               static_cast<int>(pad);
                                if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                                    ix >= static_cast<int>(W)) {
                                    continue;
                                }
                                conv += input_f[(static_cast<unsigned>(iy) * W +
                                                 static_cast<unsigned>(ix)) * C + c] *
                                        weight_f[((n * C + c) * K + ky) * K + kx];
                            }
                        }
                    }
                }
                if (with_bias) conv += bias_f[n];
                const float expected = with_silu
                    ? conv / (1.0f + std::exp(-conv))
                    : conv;
                const std::size_t out_index =
                    static_cast<std::size_t>(n / 4) * pixels_aligned * 4 +
                    (static_cast<std::size_t>(oy) * Wout + ox) * 4 + (n % 4);
                const float actual = f16_to_f32(got_h[out_index]);
                const float error = std::fabs(actual - expected);
                if (error > max_error) max_error = error;
                const float tolerance = 3e-3f + 1e-3f * std::fabs(expected);
                if (error > tolerance) {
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
        bool ok = true;
        ok = run_case("N256 1x1 H4W4 C16", 4, 4, 16, 256, 1, 1, 0,
                      false, false, false) && ok;
        ok = run_case("WeightStream 3x3 H8W8 C128 N128", 8, 8, 128, 128, 3, 1, 1,
                      false, false, false) && ok;
        ok = run_case("Spatial 3x3 H96W96 C16 N8", 96, 96, 16, 8, 3, 1, 1,
                      false, false, false) && ok;
        ok = run_case("Spatial+Stream 3x3 H32W64 C64 N32", 32, 64, 64, 32, 3, 1, 1,
                      false, false, false) && ok;
        ok = run_case("Spatial+SiLU 3x3 H96W96 C16 N8", 96, 96, 16, 8, 3, 1, 1,
                      false, false, true) && ok;
        ok = run_case("Spatial+SiLU+bias 3x3 H64W64 C32 N8", 64, 64, 32, 8, 3, 1,
                      1, false, true, true) && ok;
        ok = run_case("DW Spatial+SiLU+bias 3x3 H64W64 C32", 64, 64, 32, 32, 3, 1,
                      1, true, true, true) && ok;
        ok = run_case("WeightStream+SiLU 3x3 H8W8 C128 N128", 8, 8, 128, 128, 3, 1,
                      1, false, false, true) && ok;
        // Streamed weight blocks must fit the reserved weight banks: the
        // 8-output-channel block is 8*C*K*K*2 bytes (36 KiB at C=256, 72 KiB at
        // C=512), so C=512/K=3 needs at least 3 weight banks.
        ok = run_case("WeightStream 3x3 H20W20 C256 N64", 20, 20, 256, 64, 3, 1, 1,
                      false, false, false) && ok;
        ok = run_case("WeightStream 3x3 H20W20 C512 N64", 20, 20, 512, 64, 3, 1, 1,
                      false, false, false) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 Conv tiling test failed: %s\n", error.what());
        return 1;
    }
}
