#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_conv_internal.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Error;
    using rknpu::Program;

    constexpr unsigned H = 4;
    constexpr unsigned W = 4;
    constexpr unsigned C = 16;
    constexpr unsigned N = 8;

    try {
        Device device;
        try {
            const char* const node = std::getenv("RKNPU_NODE");
            device = node ? Device::open(node) : Device::open();
        } catch (const Error& error) {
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

        // Feature layout is [C/4][H][W][4] in FP16.
        std::vector<float> input_f(H * W * C);
        std::vector<std::uint16_t> input_h(H * W * C);
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                for (unsigned c = 0; c < C; ++c) {
                    const unsigned i = (y * W + x) * C + c;
                    input_f[i] = static_cast<float>(
                        (static_cast<int>(y * 3 + x * 5 + c) % 13) - 6) * 0.25f;
                    const std::uint16_t half = f32_to_f16(input_f[i]);
                    input_f[i] = f16_to_f32(half);
                    const std::size_t native =
                        static_cast<std::size_t>(c / 4) * H * W * 4 +
                        (static_cast<std::size_t>(y) * W + x) * 4 + (c % 4);
                    input_h[native] = half;
                }
            }
        }

        // 1x1 weights are packed as [N/8][C/16][8][16] (native layout).
        std::vector<float> weight_f(N * C);
        std::vector<std::uint16_t> weight_native(N * C, 0);
        for (unsigned n = 0; n < N; ++n) {
            for (unsigned c = 0; c < C; ++c) {
                const unsigned normal = n * C + c;
                weight_f[normal] = static_cast<float>(
                    (static_cast<int>(n * 7 + c * 3) % 11) - 5) * 0.125f;
                const std::uint16_t half = f32_to_f16(weight_f[normal]);
                weight_f[normal] = f16_to_f32(half);
                const std::size_t native =
                    static_cast<std::size_t>(n / 8) * (C / 16) * 8 * 16 +
                    static_cast<std::size_t>(c / 16) * 8 * 16 +
                    (n % 8) * 16 + (c % 16);
                weight_native[native] = half;
            }
        }

        Buffer in = device.allocate(input_h.size() * sizeof(std::uint16_t));
        Buffer w = device.allocate(weight_native.size() * sizeof(std::uint16_t));
        Buffer out = device.allocate(static_cast<std::size_t>(H) * W * N * sizeof(std::uint16_t));
        in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));
        w.write(weight_native.data(), weight_native.size() * sizeof(std::uint16_t));
        std::vector<std::uint16_t> zero(H * W * N, 0);
        out.write(zero.data(), zero.size() * sizeof(std::uint16_t));

        Program program(device);
        rknpu::detail::encode_fp16_conv2d(program, in, w, out, H, W, C, N, 1, 1,
                                           0, 0, 0, 0);
        program.submit();
        std::vector<std::uint16_t> got_h(H * W * N, 0);
        out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

        int mismatches = 0;
        float max_error = 0.0f;
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                for (unsigned n = 0; n < N; ++n) {
                    float expected = 0.0f;
                    for (unsigned c = 0; c < C; ++c) {
                        expected += input_f[(y * W + x) * C + c] * weight_f[n * C + c];
                    }
                    // The RK3566 DPU writes FP16 in [N/4][H][W][4] surfaces.
                    const std::size_t out_index =
                        static_cast<std::size_t>(n / 4) * H * W * 4 +
                        (static_cast<std::size_t>(y) * W + x) * 4 + (n % 4);
                    const float actual = f16_to_f32(got_h[out_index]);
                    const float error = std::fabs(actual - expected);
                    if (error > max_error) max_error = error;
                    if (error > 1e-2f) {
                        if (mismatches < 8) {
                            std::printf("mismatch y=%u x=%u n=%u: got %g expected %g\n",
                                        y, x, n, actual, expected);
                        }
                        ++mismatches;
                    }
                }
            }
        }
        std::printf("FP16 Conv1x1 H=%u W=%u C=%u N=%u: %d/%u mismatches, max error %g\n",
                    H, W, C, N, mismatches, H * W * N, max_error);
        return mismatches == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 Conv1x1 probe failed: %s\n", error.what());
        return 1;
    }
}
