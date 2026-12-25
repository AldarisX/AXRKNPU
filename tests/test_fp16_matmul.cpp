#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_matmul_internal.hpp"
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

std::size_t native_b_index(unsigned k, unsigned n, unsigned k_size) {
    return (static_cast<std::size_t>(n / 8) * (k_size / 16) + k / 16) * 8 * 16 +
           (n % 8) * 16 + (k % 16);
}

unsigned align4(unsigned value) {
    return (value + 3u) & ~3u;
}

struct Prepared {
    std::vector<std::uint16_t> a_normal;
    std::vector<std::uint16_t> a_native;
    std::vector<std::uint16_t> b_native;
    std::vector<float> a;
    std::vector<float> b;
};

Prepared prepare(unsigned M, unsigned K, unsigned N) {
    Prepared p;
    p.a.assign(M * K, 0.0f);
    p.b.assign(K * N, 0.0f);
    p.a_normal.resize(M * K);
    p.a_native.assign(M * K, 0);
    p.b_native.assign(K * N, 0);
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned k = 0; k < K; ++k) {
            const float value = (static_cast<float>((m * 3u + k * 5u) % 7u) - 3.0f) * 0.25f;
            const std::uint16_t half = f32_to_f16(value);
            p.a[m * K + k] = f16_to_f32(half);
            p.a_normal[m * K + k] = half;
            p.a_native[(static_cast<std::size_t>(k / 4u) * M + m) * 4u + (k % 4u)] = half;
        }
    }
    for (unsigned k = 0; k < K; ++k) {
        for (unsigned n = 0; n < N; ++n) {
            const float value = (static_cast<float>((k * 5u + n * 3u) % 11u) - 5.0f) * 0.125f;
            const std::uint16_t half = f32_to_f16(value);
            p.b[k * N + n] = f16_to_f32(half);
            p.b_native[native_b_index(k, n, K)] = half;
        }
    }
    return p;
}

bool run_case(const char* name, unsigned M, unsigned K, unsigned N, bool a_native) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    const Prepared p = prepare(M, K, N);
    Device device = Device::open();
    const std::size_t a_bytes = static_cast<std::size_t>(M) * K * 2u;
    const std::size_t b_bytes = static_cast<std::size_t>(K) * N * 2u;
    const std::size_t c_bytes =
        static_cast<std::size_t>(N / 4u) * align4(M) * 4u * 2u;
    Buffer a_buf = device.allocate(a_bytes);
    Buffer b_buf = device.allocate(b_bytes);
    Buffer c_buf = device.allocate(c_bytes);
    const auto& a_packed = a_native ? p.a_native : p.a_normal;
    a_buf.write(a_packed.data(), a_packed.size() * sizeof(std::uint16_t));
    b_buf.write(p.b_native.data(), p.b_native.size() * sizeof(std::uint16_t));
    std::vector<std::uint8_t> c_zero(c_bytes, 0);
    c_buf.write(c_zero.data(), c_zero.size());
    Program program(device);
    rknpu::detail::encode_fp16_matmul(program, a_buf, b_buf, c_buf, M, K, N, a_native);
    program.submit();
    std::vector<std::uint16_t> c(c_bytes / 2u, 0);
    c_buf.read(c.data(), c_bytes);
    int mismatches = 0;
    float max_error = 0.0f;
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned n = 0; n < N; ++n) {
            float expected = 0.0f;
            for (unsigned k = 0; k < K; ++k) {
                expected += p.a[m * K + k] * p.b[k * N + n];
            }
            const std::size_t index =
                (static_cast<std::size_t>(n / 4u) * align4(M) + m) * 4u + (n % 4u);
            const float actual = f16_to_f32(c[index]);
            const float error = std::fabs(actual - expected);
            if (error > max_error) max_error = error;
            if (error > 2e-3f + 5e-3f * std::fabs(expected)) {
                if (mismatches < 4) {
                    std::printf("%s mismatch [%u,%u]: got %g expected %g\n",
                                name, m, n, actual, expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("FP16 MatMul %s (%ux%ux%u, %s A): %d/%u mismatches, max error %g\n",
                name, M, K, N, a_native ? "native" : "normal", mismatches, M * N,
                max_error);
    return mismatches == 0;
}


bool run_public_case(const char* name, unsigned M, unsigned K, unsigned N,
                     bool a_native) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    const Prepared p = prepare(M, K, N);
    Device device = Device::open();
    Buffer b_buf = device.allocate(p.b_native.size() * sizeof(std::uint16_t));
    b_buf.write(p.b_native.data(), p.b_native.size() * sizeof(std::uint16_t));
    Tensor output = device.create_feature_tensor(Shape(
        {static_cast<int>(N), static_cast<int>(M), 1}));
    Program program(device);
    if (a_native) {
        Tensor a_feature = device.create_feature_tensor(Shape(
            {static_cast<int>(K), static_cast<int>(M), 1}));
        std::vector<float> host_a(static_cast<std::size_t>(K) * M);
        for (unsigned m = 0; m < M; ++m) {
            for (unsigned k = 0; k < K; ++k) {
                host_a[static_cast<std::size_t>(k) * M + m] = p.a[m * K + k];
            }
        }
        device.write_feature(a_feature, host_a);
        program.matmul_native_a(a_feature, b_buf, output);
    } else {
        Tensor a = device.create_tensor(TensorInfo{
            Shape({static_cast<int>(M), static_cast<int>(K)}),
            rknpu::DType::Float16});
        device.write(a, p.a_normal.data());
        program.matmul_normal_a(a, b_buf, output);
    }
    program.submit();
    const std::vector<float> got = device.read_feature(output);
    int mismatches = 0;
    float max_error = 0.0f;
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned n = 0; n < N; ++n) {
            float expected = 0.0f;
            for (unsigned k = 0; k < K; ++k) {
                expected += p.a[m * K + k] * p.b[k * N + n];
            }
            const float actual = got[static_cast<std::size_t>(n) * M + m];
            const float error = std::fabs(actual - expected);
            if (error > max_error) max_error = error;
            if (error > 2e-3f + 5e-3f * std::fabs(expected)) {
                if (mismatches < 4) {
                    std::printf("%s public mismatch [%u,%u]: got %g expected %g\n",
                                name, m, n, actual, expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("Public FP16 MatMul %s (%ux%ux%u, %s A): %d/%u mismatches, max error %g\n",
                name, M, K, N, a_native ? "native" : "normal", mismatches, M * N,
                max_error);
    return mismatches == 0;
}

bool public_error_cases() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Error;
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    Device device = Device::open();
    Buffer b = device.allocate(16 * 16 * 2u);
    Tensor out = device.create_feature_tensor(Shape({16, 4, 1}));
    Tensor feature = device.create_feature_tensor(Shape({16, 4, 1}));
    Tensor contiguous = device.create_tensor(TensorInfo{
        Shape({4, 16}), rknpu::DType::Float16});
    bool ok = true;
    auto expect = [&](ErrorCode code, auto fn) {
        try {
            fn();
        } catch (const Error& error) {
            return error.code() == code;
        }
        return false;
    };
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.matmul_native_a(contiguous, b, out);
         }) && ok;
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.matmul_normal_a(feature, b, out);
         }) && ok;
    Tensor wrong_out = device.create_feature_tensor(Shape({16, 4, 2}));
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.matmul_native_a(feature, b, wrong_out);
         }) && ok;
    return ok;
}

bool run_chain() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    constexpr unsigned M = 4, K = 64, N = 32;
    const Prepared p = prepare(M, K, N);
    Device device = Device::open();
    const std::size_t c_bytes =
        static_cast<std::size_t>(N / 4u) * align4(M) * 4u * 2u;
    Buffer a_buf = device.allocate(static_cast<std::size_t>(M) * K * 2u);
    Buffer b_buf = device.allocate(static_cast<std::size_t>(K) * N * 2u);
    Buffer c1 = device.allocate(c_bytes);
    Buffer c2 = device.allocate(c_bytes);
    a_buf.write(p.a_normal.data(), p.a_normal.size() * sizeof(std::uint16_t));
    b_buf.write(p.b_native.data(), p.b_native.size() * sizeof(std::uint16_t));
    std::vector<std::uint8_t> zero(c_bytes, 0);
    c1.write(zero.data(), zero.size());
    c2.write(zero.data(), zero.size());
    Program program(device);
    rknpu::detail::encode_fp16_matmul(program, a_buf, b_buf, c1, M, K, N);
    rknpu::detail::encode_fp16_matmul(program, a_buf, b_buf, c2, M, K, N);
    program.submit();
    std::vector<std::uint16_t> r1(c_bytes / 2u), r2(c_bytes / 2u);
    c1.read(r1.data(), c_bytes);
    c2.read(r2.data(), c_bytes);
    int mismatches = 0;
    for (std::size_t i = 0; i < r1.size(); ++i) {
        if (r1[i] != r2[i]) ++mismatches;
    }
    std::printf("FP16 MatMul two-task chain: %d mismatches\n", mismatches);
    return mismatches == 0;
}

bool run_m1_rejected() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    Device device = Device::open();
    Buffer a = device.allocate(16 * sizeof(std::uint16_t));
    Buffer b = device.allocate(16 * 8 * sizeof(std::uint16_t));
    Buffer c = device.allocate(static_cast<std::size_t>(8 / 4u) * align4(1) * 4u * 2u);
    Program program(device);
    try {
        rknpu::detail::encode_fp16_matmul(program, a, b, c, 1, 16, 8);
    } catch (const rknpu::Error& error) {
        if (error.code() == rknpu::ErrorCode::Unsupported) {
            std::printf("FP16 MatMul M=1: correctly rejected as Unsupported\n");
            return true;
        }
        std::fprintf(stderr, "FP16 MatMul M=1: unexpected error: %s\n", error.what());
        return false;
    }
    std::fprintf(stderr, "FP16 MatMul M=1: was not rejected\n");
    return false;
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
        ok = run_case("4x64x32", 4, 64, 32, false) && ok;
        ok = run_case("4x64x32", 4, 64, 32, true) && ok;
        ok = run_case("8x64x32", 8, 64, 32, false) && ok;
        ok = run_case("16x128x64", 16, 128, 64, false) && ok;
        ok = run_case("4x32x16", 4, 32, 16, true) && ok;
        ok = run_case("6x32x16", 6, 32, 16, false) && ok;
        ok = run_case("6x32x16", 6, 32, 16, true) && ok;
        ok = run_case("64x256x128", 64, 256, 128, false) && ok;
        ok = run_case("400x32x400", 400, 32, 400, false) && ok;
        ok = run_case("400x32x400", 400, 32, 400, true) && ok;
        ok = run_public_case("4x64x32", 4, 64, 32, false) && ok;
        ok = run_public_case("4x64x32", 4, 64, 32, true) && ok;
        ok = run_public_case("6x32x16", 6, 32, 16, false) && ok;
        ok = run_public_case("6x32x16", 6, 32, 16, true) && ok;
        ok = run_public_case("64x32x64", 64, 32, 64, true) && ok;
        ok = run_case("41x400x64", 41, 400, 64, false) && ok;
        ok = run_case("400x400x64", 400, 400, 64, true) && ok;
        ok = run_public_case("400x400x64", 400, 400, 64, true) && ok;
        ok = run_chain() && ok;
        ok = public_error_cases() && ok;
        ok = run_m1_rejected() && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 MatMul test failed: %s\n", error.what());
        return 1;
    }
}
