#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_conv_internal.hpp"
#include "fp16_upsample_internal.hpp"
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
            const float value = static_cast<float>(mantissa) / 1024.0f / 16384.0f;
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

unsigned align4(unsigned value) {
    return (value + 3u) & ~3u;
}

float sample_value(unsigned index) {
    return static_cast<float>((index * 37u + 11u) % 101u) / 64.0f - 0.78125f;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned C) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;

    const unsigned Hout = H * 2;
    const unsigned Wout = W * 2;
    const unsigned in_plane = align4(H * W);
    const unsigned out_plane = Hout * Wout;

    Device device = Device::open();
    std::vector<std::uint16_t> input_h(
        static_cast<std::size_t>(C / 4) * in_plane * 4, 0);
    std::vector<float> input_f(H * W * C, 0.0f);
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                const unsigned logical = (c * H + y) * W + x;
                const float value = sample_value(logical);
                input_f[(y * W + x) * C + c] = value;
                const std::size_t native =
                    static_cast<std::size_t>(c / 4) * in_plane * 4 +
                    (static_cast<std::size_t>(y) * W + x) * 4 + (c % 4);
                input_h[native] = f32_to_f16(value);
            }
        }
    }

    Buffer in = device.allocate(input_h.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(C / 4) * out_plane * 4 *
                                 sizeof(std::uint16_t));
    in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));

    Program program(device);
    rknpu::detail::encode_fp16_upsample2x(program, in, out, H, W, C);
    program.submit();
    std::vector<std::uint16_t> got_h(static_cast<std::size_t>(C / 4) * out_plane * 4,
                                     0);
    out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                const float expected = input_f[(y * W + x) * C + c];
                for (unsigned dy = 0; dy < 2; ++dy) {
                    for (unsigned dx = 0; dx < 2; ++dx) {
                        const unsigned oy = y * 2 + dy;
                        const unsigned ox = x * 2 + dx;
                        const std::size_t index =
                            static_cast<std::size_t>(c / 4) * out_plane * 4 +
                            (static_cast<std::size_t>(oy) * Wout + ox) * 4 + (c % 4);
                        const float actual = f16_to_f32(got_h[index]);
                        if (std::fabs(actual - expected) > 1e-6f) {
                            if (mismatches < 8) {
                                std::printf("%s mismatch c=%u y=%u x=%u: got %g expected %g\n",
                                            name, c, oy, ox, actual, expected);
                            }
                            ++mismatches;
                        }
                    }
                }
            }
        }
    }
    std::printf("%s: %d/%u mismatches\n", name, mismatches, C * Hout * Wout);
    return mismatches == 0;
}


bool run_chain_upsample_conv() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    constexpr unsigned H = 4, W = 4, C = 16, N = 8;
    constexpr unsigned Hout = H * 2, Wout = W * 2;
    const unsigned in_plane = align4(H * W);
    const unsigned out_plane = Hout * Wout;

    Device device = Device::open();
    std::vector<std::uint16_t> input_h(
        static_cast<std::size_t>(C / 4) * in_plane * 4, 0);
    std::vector<float> input_f(H * W * C, 0.0f);
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                const unsigned logical = (c * H + y) * W + x;
                const float value = sample_value(logical);
                input_f[(y * W + x) * C + c] = value;
                const std::size_t native =
                    static_cast<std::size_t>(c / 4) * in_plane * 4 +
                    (static_cast<std::size_t>(y) * W + x) * 4 + (c % 4);
                input_h[native] = f32_to_f16(value);
            }
        }
    }
    std::vector<float> weight_f(N * C, 0.0f);
    std::vector<std::uint16_t> weight_h(
        static_cast<std::size_t>(N / 8) * (C / 16) * 8 * 16, 0);
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned c = 0; c < C; ++c) {
            const float value = (static_cast<float>((n * 7u + c * 3u) % 11u) - 5.0f) *
                                0.125f;
            weight_f[n * C + c] = value;
            const std::size_t native =
                static_cast<std::size_t>(n / 8) * (C / 16) * 8 * 16 +
                static_cast<std::size_t>(c / 16) * 8 * 16 +
                (n % 8) * 16 + (c % 16);
            weight_h[native] = f32_to_f16(value);
        }
    }

    Buffer in = device.allocate(input_h.size() * sizeof(std::uint16_t));
    Buffer mid = device.allocate(static_cast<std::size_t>(C / 4) * out_plane * 4 *
                                 sizeof(std::uint16_t));
    Buffer weight = device.allocate(weight_h.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * out_plane * 4 *
                                 sizeof(std::uint16_t));
    in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));
    weight.write(weight_h.data(), weight_h.size() * sizeof(std::uint16_t));
    Program program(device);
    rknpu::detail::encode_fp16_upsample2x(program, in, mid, H, W, C);
    rknpu::detail::encode_fp16_conv2d(program, mid, weight, out, Hout, Wout, C,
                                      N, 1, 1, 0, 0, 0, 0);
    program.submit();
    std::vector<std::uint16_t> got_h(static_cast<std::size_t>(N / 4) * out_plane * 4,
                                     0);
    out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned y = 0; y < Hout; ++y) {
            for (unsigned x = 0; x < Wout; ++x) {
                float expected = 0.0f;
                const unsigned iy = y / 2, ix = x / 2;
                for (unsigned c = 0; c < C; ++c) {
                    expected += input_f[(iy * W + ix) * C + c] * weight_f[n * C + c];
                }
                const std::size_t index =
                    static_cast<std::size_t>(n / 4) * out_plane * 4 +
                    (static_cast<std::size_t>(y) * Wout + x) * 4 + (n % 4);
                const float actual = f16_to_f32(got_h[index]);
                if (std::fabs(actual - expected) > 1e-2f) ++mismatches;
            }
        }
    }
    std::printf("Upsample->Conv1x1 chain: %d/%u mismatches\n", mismatches,
                N * Hout * Wout);
    return mismatches == 0;
}

bool run_followup_conv() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    constexpr unsigned H = 4, W = 4, C = 16, N = 8;
    Device device = Device::open();
    Buffer in = device.allocate(static_cast<std::size_t>(C / 4) * H * W * 4 * 2);
    Buffer w = device.allocate(static_cast<std::size_t>(N / 8) * (C / 16) * 8 * 16 * 2);
    Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * H * W * 4 * 2);
    std::vector<std::uint8_t> zeros_in(C * H * W * 2, 0);
    std::vector<std::uint8_t> zeros_w(N * C * 2, 0);
    std::vector<std::uint8_t> zeros_out(N * H * W * 2, 0);
    in.write(zeros_in.data(), zeros_in.size());
    w.write(zeros_w.data(), zeros_w.size());
    out.write(zeros_out.data(), zeros_out.size());
    Program program(device);
    rknpu::detail::encode_fp16_conv2d(program, in, w, out, H, W, C, N,
                                      1, 1, 0, 0, 0, 0);
    program.submit();
    std::printf("non-PPU job after Upsample: completed\n");
    return true;
}

}  // namespace

int main() {
    try {
        {
            using rknpu::Device;
            using rknpu::Error;
            try {
                Device probe = Device::open();
                if (const int skipped = test_support::skip_unless_rk356x(probe);
                    skipped) {
                    return skipped;
                }
            } catch (const Error& error) {
                if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
                    error.code() == rknpu::ErrorCode::PermissionDenied) {
                    std::printf("skipped: %s\n", error.what());
                    return 77;
                }
                throw;
            }
        }
        bool ok = true;
        ok = run_case("Upsample 2x 4x4 C16", 4, 4, 16) && ok;
        ok = run_case("Upsample 2x 5x5 C16", 5, 5, 16) && ok;
        ok = run_case("Upsample 2x 4x4 C32", 4, 4, 32) && ok;
        ok = run_case("Upsample 2x 8x8 C16", 8, 8, 16) && ok;
        ok = run_case("Upsample 2x 3x7 C16", 3, 7, 16) && ok;
        ok = run_case("Upsample 2x 8x8 C64", 8, 8, 64) && ok;
        ok = run_case("Upsample 2x 32x32 C16", 32, 32, 16) && ok;
        ok = run_case("Upsample 2x 20x20 C64", 20, 20, 64) && ok;
        ok = run_case("Upsample 2x 20x20 C256", 20, 20, 256) && ok;
        ok = run_case("Upsample 2x 40x40 C128", 40, 40, 128) && ok;
        ok = run_case("Upsample 2x 80x80 C64", 80, 80, 64) && ok;
        ok = run_chain_upsample_conv() && ok;
        if (!run_followup_conv()) ok = false;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 Upsample test failed: %s\n", error.what());
        return 1;
    }
}
