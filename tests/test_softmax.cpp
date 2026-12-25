#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <algorithm>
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

bool run_case(const char* name, unsigned C, unsigned H) {
    using rknpu::Device;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    Device device = Device::open();
    Tensor input = device.create_feature_tensor(Shape({static_cast<int>(C),
                                                        static_cast<int>(H), 1}));
    Tensor output = device.create_feature_tensor(Shape({static_cast<int>(C),
                                                         static_cast<int>(H), 1}));
    std::vector<float> host(static_cast<std::size_t>(C) * H);
    std::vector<float> rounded(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<float>(static_cast<int>((i * 37u + 11u) % 97u) - 48) / 8.0f;
        rounded[i] = f16_to_f32(f32_to_f16(host[i]));
    }
    device.write_feature(input, host);
    Program program(device);
    program.softmax(input, output);
    program.submit();
    const std::vector<float> got = device.read_feature(output);
    double max_abs = 0.0;
    double max_sum_err = 0.0;
    for (unsigned c = 0; c < C; ++c) {
        double maximum = -1e300;
        for (unsigned h = 0; h < H; ++h) {
            maximum = std::max(maximum, static_cast<double>(rounded[c * H + h]));
        }
        double total = 0.0;
        for (unsigned h = 0; h < H; ++h) {
            total += std::exp(static_cast<double>(rounded[c * H + h]) - maximum);
        }
        double sum_got = 0.0;
        for (unsigned h = 0; h < H; ++h) {
            const double expected =
                std::exp(static_cast<double>(rounded[c * H + h]) - maximum) / total;
            const double actual = got[c * H + h];
            max_abs = std::max(max_abs, std::fabs(actual - expected));
            sum_got += actual;
        }
        max_sum_err = std::max(max_sum_err, std::fabs(sum_got - 1.0));
    }
    std::printf("%s: max_abs %g max_sum_err %g\n", name, max_abs, max_sum_err);
    return max_abs < 2e-3 && max_sum_err < 5e-3;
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
        ok = run_case("softmax C16 H1", 16, 1) && ok;
        ok = run_case("softmax C16 H2", 16, 2) && ok;
        ok = run_case("softmax C16 H3", 16, 3) && ok;
        ok = run_case("softmax C16 H8", 16, 8) && ok;
        ok = run_case("softmax C16 H9", 16, 9) && ok;
        ok = run_case("softmax C16 H16", 16, 16) && ok;
        ok = run_case("softmax C16 H31", 16, 31) && ok;
        ok = run_case("softmax C16 H64", 16, 64) && ok;
        ok = run_case("softmax C16 H400", 16, 400) && ok;
        ok = run_case("softmax C32 H16", 32, 16) && ok;
        ok = run_case("softmax C400 H400", 400, 400) && ok;
        auto rejected = [](ErrorCode code, auto fn) {
            try {
                fn();
            } catch (const Error& error) {
                return error.code() == code;
            }
            return false;
        };
        {
            using rknpu::Program;
            using rknpu::Shape;
            using rknpu::Tensor;
            Device device = Device::open();
            Tensor a = device.create_feature_tensor(Shape({16, 4, 1}));
            Tensor b = device.create_feature_tensor(Shape({16, 4, 1}));
            Tensor out5 = device.create_feature_tensor(Shape({16, 5, 1}));
            Tensor w2 = device.create_feature_tensor(Shape({16, 4, 2}));
            Tensor c8 = device.create_feature_tensor(Shape({8, 4, 1}));
            Tensor h1023 = device.create_feature_tensor(Shape({16, 1023, 1}));
            ok = rejected(ErrorCode::InvalidArgument, [&] {
                     Program p(device);
                     p.softmax(a, out5);
                 }) && ok;
            ok = rejected(ErrorCode::Unsupported, [&] {
                     Program p(device);
                     p.softmax(w2, w2);
                 }) && ok;
            ok = rejected(ErrorCode::Unsupported, [&] {
                     Program p(device);
                     p.softmax(c8, c8);
                 }) && ok;
            ok = rejected(ErrorCode::Unsupported, [&] {
                     Program p(device);
                     p.softmax(h1023, h1023);
                 }) && ok;
        }
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Softmax test failed: %s\n", error.what());
        return 1;
    }
}
