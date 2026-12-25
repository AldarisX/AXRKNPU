#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_pool_internal.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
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

unsigned align4(unsigned value) {
    return (value + 3u) & ~3u;
}

float pool_value(unsigned index) {
    return static_cast<float>((index * 37u + 11u) % 101u) / 64.0f - 0.78125f;
}

bool run_case(const char* name, unsigned H, unsigned W, unsigned C,
              unsigned kh, unsigned kw, unsigned sh, unsigned sw,
              unsigned pt, unsigned pb, unsigned pl, unsigned pr) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;

    const unsigned Hout = (H + pt + pb - kh) / sh + 1;
    const unsigned Wout = (W + pl + pr - kw) / sw + 1;
    const unsigned in_plane = align4(H * W);
    const unsigned out_plane = align4(Hout * Wout);

    Device device = Device::open();
    std::vector<float> input_f(H * W * C, 0.0f);
    std::vector<std::uint16_t> input_h(static_cast<std::size_t>(C / 4) *
                                       in_plane * 4, 0);
    for (unsigned y = 0; y < H; ++y) {
        for (unsigned x = 0; x < W; ++x) {
            for (unsigned c = 0; c < C; ++c) {
                const unsigned logical = (c * H + y) * W + x;
                const float value = pool_value(logical);
                input_f[(y * W + x) * C + c] = value;
                const std::size_t native =
                    static_cast<std::size_t>(c / 4) * in_plane * 4 +
                    (static_cast<std::size_t>(y) * W + x) * 4 + (c % 4);
                input_h[native] = f32_to_f16(value);
            }
        }
    }

    Buffer in = device.allocate(input_h.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(C / 4) *
                                 out_plane * 4 * sizeof(std::uint16_t));
    in.write(input_h.data(), input_h.size() * sizeof(std::uint16_t));

    Program program(device);
    rknpu::detail::encode_fp16_maxpool2d(program, in, out, H, W, C, kh, kw,
                                         sh, sw, pt, pb, pl, pr);
    program.submit();
    std::vector<std::uint16_t> got_h(static_cast<std::size_t>(C / 4) *
                                     out_plane * 4, 0);
    out.read(got_h.data(), got_h.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned oy = 0; oy < Hout; ++oy) {
            for (unsigned ox = 0; ox < Wout; ++ox) {
                float best = -std::numeric_limits<float>::infinity();
                for (unsigned ky = 0; ky < kh; ++ky) {
                    for (unsigned kx = 0; kx < kw; ++kx) {
                        const int iy = static_cast<int>(oy * sh + ky) -
                                       static_cast<int>(pt);
                        const int ix = static_cast<int>(ox * sw + kx) -
                                       static_cast<int>(pl);
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                            ix >= static_cast<int>(W)) {
                            continue;
                        }
                        const float value = input_f[
                            (static_cast<unsigned>(iy) * W +
                             static_cast<unsigned>(ix)) * C + c];
                        if (value > best) best = value;
                    }
                }
                const std::size_t index =
                    static_cast<std::size_t>(c / 4) * out_plane * 4 +
                    (static_cast<std::size_t>(oy) * Wout + ox) * 4 + (c % 4);
                const float actual = f16_to_f32(got_h[index]);
                if (std::fabs(actual - best) > 1e-6f) {
                    if (mismatches < 8) {
                        std::printf("%s mismatch c=%u y=%u x=%u: got %g expected %g\n",
                                    name, c, oy, ox, actual, best);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("%s: %d/%u mismatches\n", name, mismatches, C * Hout * Wout);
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
        ok = run_case("MaxPool 5x5 s1 p2 8x8 C16", 8, 8, 16, 5, 5, 1, 1,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 20x20 C128", 20, 20, 128, 5, 5, 1, 1, 2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 40x40 C256", 40, 40, 256, 5, 5, 1, 1, 2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 8x8 C16", 8, 8, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s2 p1 8x8 C16", 8, 8, 16, 3, 3, 2, 2,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 5x5 C16", 5, 5, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 8x8 C32", 8, 8, 32, 5, 5, 1, 1,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 64x64 C16", 64, 64, 16, 5, 5, 1, 1,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 3x3 s2 p1 7x9 C16", 7, 9, 16, 3, 3, 2, 2,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 8x17 C16", 8, 17, 16, 5, 5, 1, 1,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 5x5 s1 p2 64x20 C16", 64, 20, 16, 5, 5, 1, 1,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 8x33 C16", 8, 33, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 8x200 C16", 8, 200, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 64x32 C16", 64, 32, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 64x64 C16", 64, 64, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x3 s1 p1 128x16 C16", 128, 16, 16, 3, 3, 1, 1,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 5x5 s2 p2 8x16 C16", 8, 16, 16, 5, 5, 2, 2,
                      2, 2, 2, 2) && ok;
        ok = run_case("MaxPool 3x3 s2 p1 8x64 C16", 8, 64, 16, 3, 3, 2, 2,
                      1, 1, 1, 1) && ok;
        ok = run_case("MaxPool 3x1 s1 8x8 C4", 8, 8, 4, 3, 1, 1, 1,
                      0, 0, 0, 0) && ok;
        ok = run_case("MaxPool 3x1 s1 p1 8x8 C4", 8, 8, 4, 3, 1, 1, 1,
                      1, 1, 0, 0) && ok;
        ok = run_case("MaxPool 5x1 s1 p2 8x8 C8", 8, 8, 8, 5, 1, 1, 1,
                      2, 2, 0, 0) && ok;
        ok = run_case("MaxPool 8x1 s8 32x8 C4", 32, 8, 4, 8, 1, 8, 1,
                      0, 0, 0, 0) && ok;
        ok = run_case("MaxPool 4x1 s4 32x8 C4", 32, 8, 4, 4, 1, 4, 1,
                      0, 0, 0, 0) && ok;
        ok = run_case("MaxPool 1x3 s1 8x8 C4", 8, 8, 4, 1, 3, 1, 1,
                      0, 0, 0, 0) && ok;
        ok = run_case("MaxPool 3x1 s1 8x8 C32", 8, 8, 32, 3, 1, 1, 1,
                      0, 0, 0, 0) && ok;
        ok = run_case("MaxPool 8x1 s8 16x100 C4", 16, 100, 4, 8, 1, 8, 1,
                      0, 0, 0, 0) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 MaxPool test failed: %s\n", error.what());
        return 1;
    }
}
