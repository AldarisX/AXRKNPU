#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_conv_internal.hpp"
#include "fp16_ew_internal.hpp"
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

float sample_a(unsigned index) {
    return static_cast<float>((index * 37u + 11u) % 101u) / 64.0f - 0.78125f;
}

float sample_b(unsigned index) {
    return 0.125f + static_cast<float>((index * 53u + 7u) % 97u) / 64.0f;
}

enum class TestOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
};

std::vector<std::uint16_t> pack_tensor(unsigned h, unsigned w, unsigned c,
                                       bool which) {
    const unsigned plane = align4(h * w);
    std::vector<std::uint16_t> data(
        static_cast<std::size_t>(c / 4) * plane * 4, 0);
    for (unsigned ch = 0; ch < c; ++ch) {
        for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                const unsigned logical = (ch * h + y) * w + x;
                const float value = which ? sample_b(logical) : sample_a(logical);
                const std::size_t native =
                    static_cast<std::size_t>(ch / 4) * plane * 4 +
                    (static_cast<std::size_t>(y) * w + x) * 4 + (ch % 4);
                data[native] = f32_to_f16(value);
            }
        }
    }
    return data;
}

bool run_case(const char* name, TestOp op, unsigned h, unsigned w,
              unsigned c) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    const unsigned plane = align4(h * w);
    const unsigned groups = c / 4;
    Device device = Device::open();
    const std::vector<std::uint16_t> a = pack_tensor(h, w, c, false);
    const std::vector<std::uint16_t> b = pack_tensor(h, w, c, true);
    Buffer in_a = device.allocate(a.size() * sizeof(std::uint16_t));
    Buffer in_b = device.allocate(b.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(groups) * plane * 4 *
                                 sizeof(std::uint16_t));
    in_a.write(a.data(), a.size() * sizeof(std::uint16_t));
    in_b.write(b.data(), b.size() * sizeof(std::uint16_t));
    Program program(device);
    switch (op) {
    case TestOp::Add:
        rknpu::detail::encode_fp16_add(program, in_a, in_b, out, h, w, c);
        break;
    case TestOp::Sub:
        rknpu::detail::encode_fp16_sub(program, in_a, in_b, out, h, w, c);
        break;
    case TestOp::Mul:
        rknpu::detail::encode_fp16_mul(program, in_a, in_b, out, h, w, c);
        break;
    case TestOp::Div:
        rknpu::detail::encode_fp16_div(program, in_a, in_b, out, h, w, c);
        break;
    case TestOp::Max:
        rknpu::detail::encode_fp16_max(program, in_a, in_b, out, h, w, c);
        break;
    }
    program.submit();
    std::vector<std::uint16_t> got(static_cast<std::size_t>(groups) * plane * 4, 0);
    out.read(got.data(), got.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned ch = 0; ch < c; ++ch) {
        for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                const unsigned logical = (ch * h + y) * w + x;
                const float va = sample_a(logical);
                const float vb = sample_b(logical);
                float expected = 0.0f;
                switch (op) {
                case TestOp::Add: expected = va + vb; break;
                case TestOp::Sub: expected = va - vb; break;
                case TestOp::Mul: expected = va * vb; break;
                case TestOp::Div: expected = va / vb; break;
                case TestOp::Max: expected = (va > vb) ? va : vb; break;
                }
                const float tolerance = (op == TestOp::Div) ? 2e-2f : 3e-3f;
                const std::size_t native =
                    static_cast<std::size_t>(ch / 4) * plane * 4 +
                    (static_cast<std::size_t>(y) * w + x) * 4 + (ch % 4);
                const float actual = f16_to_f32(got[native]);
                if (std::fabs(actual - expected) > tolerance) {
                    if (mismatches < 4) {
                        std::printf("%s mismatch c=%u y=%u x=%u: got %g expected %g\n",
                                    name, ch, y, x, actual, expected);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("%s: %d/%u mismatches\n", name, mismatches, c * h * w);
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
    std::printf("non-PPU job after Add/Mul: completed\n");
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
        ok = run_case("Add 8x8 C16", TestOp::Add, 8, 8, 16) && ok;
        ok = run_case("Sub 8x8 C16", TestOp::Sub, 8, 8, 16) && ok;
        ok = run_case("Mul 8x8 C16", TestOp::Mul, 8, 8, 16) && ok;
        ok = run_case("Div 8x8 C16", TestOp::Div, 8, 8, 16) && ok;
        ok = run_case("Max 8x8 C16", TestOp::Max, 8, 8, 16) && ok;
        ok = run_case("Add 8x8 C32", TestOp::Add, 8, 8, 32) && ok;
        ok = run_case("Mul 8x8 C32", TestOp::Mul, 8, 8, 32) && ok;
        ok = run_case("Add 5x5 C16", TestOp::Add, 5, 5, 16) && ok;
        ok = run_case("Sub 5x5 C16", TestOp::Sub, 5, 5, 16) && ok;
        ok = run_case("Mul 5x5 C16", TestOp::Mul, 5, 5, 16) && ok;
        ok = run_case("Div 5x5 C16", TestOp::Div, 5, 5, 16) && ok;
        ok = run_case("Max 3x7 C16", TestOp::Max, 3, 7, 16) && ok;
        ok = run_case("Add 3x7 C16", TestOp::Add, 3, 7, 16) && ok;
        ok = run_case("Mul 20x20 C32", TestOp::Mul, 20, 20, 32) && ok;
        ok = run_case("Div 8x8 C32", TestOp::Div, 8, 8, 32) && ok;
        ok = run_case("Add 32x32 C16", TestOp::Add, 32, 32, 16) && ok;
        if (!run_followup_conv()) ok = false;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 elementwise test failed: %s\n", error.what());
        return 1;
    }
}
