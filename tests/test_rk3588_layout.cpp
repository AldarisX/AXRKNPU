#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "arch/fp16.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using rknpu::DType;
using rknpu::Buffer;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;
using rknpu::TensorInfo;

float q(float v) { return rknpu::arch::f16_to_f32(rknpu::arch::f32_to_f16(v)); }

bool run_f2n(Device& device, const char* name, unsigned c, unsigned t,
             bool to_feature) {
    std::vector<float> a(static_cast<std::size_t>(c) * t);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = q(static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f);
    }
    int mismatches = 0;
    if (!to_feature) {
        Tensor feature = device.create_feature_tensor(
            Shape({static_cast<int>(c), static_cast<int>(t), 1}));
        device.write_feature(feature, a);
        Tensor normal = device.create_tensor(TensorInfo{
            Shape({static_cast<int>(t), static_cast<int>(c)}), DType::Float16});
        Program p(device);
        p.feature_to_normal(feature, normal);
        p.submit();
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(t) * c);
        normal.buffer().read(bits.data(), bits.size() * 2u);
        for (unsigned tt = 0; tt < t; ++tt) {
            for (unsigned cc = 0; cc < c; ++cc) {
                const float got =
                    rknpu::arch::f16_to_f32(bits[static_cast<std::size_t>(tt) * c + cc]);
                const float expected = q(a[static_cast<std::size_t>(cc) * t + tt]);
                if (std::fabs(got - expected) > 1e-6f) {
                    if (mismatches < 4) {
                        std::printf("%s F2N mismatch t%u c%u: got %g expected %g\n",
                                    name, tt, cc, got, expected);
                    }
                    ++mismatches;
                }
            }
        }
    } else {
        std::vector<std::uint16_t> bits(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            bits[i] = rknpu::arch::f32_to_f16(a[i]);
        }
        Tensor normal = device.create_tensor(TensorInfo{
            Shape({static_cast<int>(t), static_cast<int>(c)}), DType::Float16});
        device.write(normal, bits.data());
        Tensor feature = device.create_feature_tensor(
            Shape({static_cast<int>(c), static_cast<int>(t), 1}));
        Program p(device);
        p.normal_to_feature(normal, feature);
        p.submit();
        const std::vector<float> got = device.read_feature(feature);
        for (unsigned cc = 0; cc < c; ++cc) {
            for (unsigned tt = 0; tt < t; ++tt) {
                const float expected = q(a[static_cast<std::size_t>(tt) * c + cc]);
                const float g = got[static_cast<std::size_t>(cc) * t + tt];
                if (std::fabs(g - expected) > 1e-6f) {
                    if (mismatches < 4) {
                        std::printf("%s N2F mismatch t%u c%u: got %g expected %g\n",
                                    name, tt, cc, g, expected);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("RK3588 %s %s (C=%u T=%u): %d mismatches\n",
                to_feature ? "N2F" : "F2N", name, c, t, mismatches);
    return mismatches == 0;
}

bool run_bpack(Device& device, const char* name, unsigned n, unsigned k,
               bool destination_zero_filled = false) {
    std::vector<float> src(static_cast<std::size_t>(n) * k);
    for (std::size_t i = 0; i < src.size(); ++i) {
        src[i] = q(static_cast<float>((i * 29u + 7u) % 41u) / 16.0f - 1.0f);
    }
    Tensor transposed = device.create_tensor(TensorInfo{
        Shape({static_cast<int>(n), static_cast<int>(k)}), DType::Float16});
    std::vector<std::uint16_t> bits(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) bits[i] = rknpu::arch::f32_to_f16(src[i]);
    device.write(transposed, bits.data());
    const std::uint32_t npad = (n + 31u) & ~31u;
    const std::uint32_t kpad = (k + 31u) & ~31u;
    const std::size_t expected_bytes = device.matmul_b_storage_bytes(n, k);
    if (expected_bytes != static_cast<std::size_t>(npad) * kpad * 2u) {
        std::printf("%s B pack storage query mismatch: got %zu expected %zu\n",
                    name, expected_bytes,
                    static_cast<std::size_t>(npad) * kpad * 2u);
        return false;
    }
    rknpu::Buffer native = device.allocate(expected_bytes);
    Program p(device);
    p.pack_matmul_b_transposed(transposed, native, destination_zero_filled);
    p.submit();
    std::vector<std::uint16_t> got(static_cast<std::size_t>(npad) * kpad);
    native.read(got.data(), got.size() * 2u);
    // Host reference: normal B[k][n] = src[n][k] packed by the device helper.
    std::vector<float> b(static_cast<std::size_t>(k) * n);
    for (unsigned kk = 0; kk < k; ++kk)
        for (unsigned nn = 0; nn < n; ++nn)
            b[static_cast<std::size_t>(kk) * n + nn] = src[static_cast<std::size_t>(nn) * k + kk];
    const std::vector<std::uint16_t> expected = device.pack_matmul_weight_fp16(b, k, n);
    int mismatches = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i]) {
            if (mismatches < 4) {
                std::printf("%s B pack mismatch word %zu: got %04x expected %04x\n",
                            name, i, got[i], expected[i]);
            }
            ++mismatches;
        }
    }
    std::printf("RK3588 B pack %s (N=%u K=%u): %d mismatches\n",
                name, n, k, mismatches);
    return mismatches == 0;
}

bool run_bpack_from_feature(Device& device, const char* name, unsigned n,
                            unsigned k) {
    if (k != 32u) {
        std::printf("%s direct B test requires K=32\n", name);
        return false;
    }
    // Feature [C=K][H=N][W=1] written from host as NCHW; feature_to_normal
    // should produce the same native B bytes as packing a [N][K] normal.
    std::vector<float> feature(static_cast<std::size_t>(k) * n);
    for (std::size_t i = 0; i < feature.size(); ++i) {
        feature[i] = q(static_cast<float>((i * 29u + 7u) % 41u) / 16.0f - 1.0f);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(k), static_cast<int>(n), 1}));
    device.write_feature(input, feature);
    const std::size_t expected_bytes = device.matmul_b_storage_bytes(n, k);
    Buffer native = device.allocate(expected_bytes);
    Tensor normal = device.create_tensor(
        native, TensorInfo{Shape({static_cast<int>(n), static_cast<int>(k)}),
                           DType::Float16});
    Program p(device);
    p.feature_to_normal(input, normal);
    p.submit();
    const std::uint32_t npad = (n + 31u) & ~31u;
    const std::uint32_t kpad = (k + 31u) & ~31u;
    std::vector<std::uint16_t> got(static_cast<std::size_t>(npad) * kpad);
    native.read(got.data(), got.size() * 2u);
    std::vector<float> b(static_cast<std::size_t>(k) * n);
    for (unsigned kk = 0; kk < k; ++kk)
        for (unsigned nn = 0; nn < n; ++nn)
            b[static_cast<std::size_t>(kk) * n + nn] =
                feature[static_cast<std::size_t>(kk) * n + nn];
    const std::vector<std::uint16_t> expected =
        device.pack_matmul_weight_fp16(b, k, n);
    int mismatches = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i]) {
            if (mismatches < 4) {
                std::printf("%s direct B mismatch word %zu: got %04x expected %04x\n",
                            name, i, got[i], expected[i]);
            }
            ++mismatches;
        }
    }
    std::printf("RK3588 B pack %s from feature (N=%u K=%u): %d mismatches\n",
                name, n, k, mismatches);
    return mismatches == 0;
}

bool run_transpose(Device& device, const char* name, unsigned c, unsigned t) {
    std::vector<float> a(static_cast<std::size_t>(c) * t);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] = q(static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(t), 1}));
    device.write_feature(input, a);
    Tensor output = device.create_feature_tensor(
        Shape({static_cast<int>(t), static_cast<int>(c), 1}));
    Program p(device);
    p.transpose_feature(input, output);
    p.submit();
    const std::vector<float> got = device.read_feature(output);
    int mismatches = 0;
    for (unsigned tt = 0; tt < t; ++tt) {
        for (unsigned cc = 0; cc < c; ++cc) {
            const float expected = q(a[static_cast<std::size_t>(cc) * t + tt]);
            const float g = got[static_cast<std::size_t>(tt) * c + cc];
            if (std::fabs(g - expected) > 1e-6f) {
                if (mismatches < 4)
                    std::printf("%s transpose mismatch [%u,%u]: got %g expected %g\n",
                                name, tt, cc, g, expected);
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 transpose %s (C=%u T=%u): %d mismatches\n",
                name, c, t, mismatches);
    return mismatches == 0;
}

bool run_transpose_concat(Device& device, const char* name, unsigned c,
                          unsigned t, unsigned count, unsigned stride) {
    std::vector<std::vector<float>> inputs(count);
    std::vector<Tensor> input_tensors;
    input_tensors.reserve(count);
    for (unsigned h = 0; h < count; ++h) {
        std::vector<float> a(static_cast<std::size_t>(c) * t);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = q(static_cast<float>((i * 37u + 11u + h * 17u) % 101u) /
                     16.0f - 3.0f);
        }
        inputs[h] = a;
        Tensor input = device.create_feature_tensor(
            Shape({static_cast<int>(c), static_cast<int>(t), 1}));
        device.write_feature(input, a);
        input_tensors.push_back(input);
    }
    Tensor output = device.create_feature_tensor(
        Shape({static_cast<int>(count * stride), static_cast<int>(c), 1}));
    Program p(device);
    p.transpose_feature_concat(input_tensors, output);
    p.submit();
    const std::vector<float> got = device.read_feature(output);
    int mismatches = 0;
    int pad_mismatches = 0;
    for (unsigned h = 0; h < count; ++h) {
        for (unsigned tt = 0; tt < t; ++tt) {
            for (unsigned cc = 0; cc < c; ++cc) {
                const float expected =
                    inputs[h][static_cast<std::size_t>(cc) * t + tt];
                const float g = got[
                    static_cast<std::size_t>(h * stride + tt) * c + cc];
                if (std::fabs(g - expected) > 1e-6f) {
                    if (mismatches < 4) {
                        std::printf(
                            "%s concat mismatch head %u [%u,%u]: got %g expected %g\n",
                            name, h, tt, cc, g, expected);
                    }
                    ++mismatches;
                }
            }
            for (unsigned kk = t; kk < stride; ++kk) {
                for (unsigned cc = 0; cc < c; ++cc) {
                    const float g = got[
                        static_cast<std::size_t>(h * stride + kk) * c + cc];
                    if (g != 0.0f) ++pad_mismatches;
                }
            }
        }
    }
    std::printf(
        "RK3588 transpose concat %s (C=%u T=%u heads=%u stride=%u): %d mismatches, %d pad\n",
        name, c, t, count, stride, mismatches, pad_mismatches);
    return mismatches == 0 && pad_mismatches == 0;
}

}  // namespace

int main() {
    try {
        Device device;
        try {
            device = Device::open();
        } catch (const Error& error) {
            if (error.code() == ErrorCode::DeviceNotFound ||
                error.code() == ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk3588(device);
            skipped != 0) return skipped;
        bool ok = true;
        ok = run_f2n(device, "c32t400", 32, 400, false) && ok;
        ok = run_f2n(device, "c64t400", 64, 400, false) && ok;
        ok = run_f2n(device, "c400t400", 400, 400, false) && ok;
        ok = run_f2n(device, "c64t400", 64, 400, true) && ok;
        ok = run_f2n(device, "c400t400", 400, 400, true) && ok;
        ok = run_f2n(device, "c8t1", 8, 1, false) && ok;
        ok = run_f2n(device, "c8t1024", 8, 1024, false) && ok;
        ok = run_f2n(device, "c8t1025", 8, 1025, false) && ok;
        ok = run_f2n(device, "c8t2048", 8, 2048, false) && ok;
        ok = run_f2n(device, "c8t4096", 8, 4096, false) && ok;
        ok = run_f2n(device, "c4096t400", 4096, 400, false) && ok;
        ok = run_f2n(device, "c64t1", 64, 1, true) && ok;
        ok = run_bpack(device, "n400k32", 400, 32) && ok;
        ok = run_bpack(device, "n64k400", 64, 400) && ok;
        ok = run_bpack(device, "n400k32_zeroed", 400, 32, true) && ok;
        ok = run_bpack(device, "n400k416_zeroed", 400, 416, true) && ok;
        ok = run_bpack(device, "n64k400_zeroed", 64, 400, true) && ok;
        ok = run_bpack_from_feature(device, "n400k32_direct", 400, 32) && ok;
        ok = run_transpose(device, "c256t64", 256, 64) && ok;
        ok = run_transpose(device, "c256t8", 256, 8) && ok;
        ok = run_transpose(device, "c16t64", 16, 64) && ok;
        ok = run_transpose(device, "c64t400", 64, 400) && ok;
        ok = run_transpose(device, "c400t400", 400, 400) && ok;
        ok = run_transpose_concat(device, "c400t400h4pad", 400, 400, 4,
                                  416) && ok;
        ok = run_transpose_concat(device, "c400t400h4", 400, 400, 4,
                                  400) && ok;
        ok = run_transpose_concat(device, "c400t400h2pad", 400, 400, 2,
                                  416) && ok;
        ok = run_transpose_concat(device, "c64t64h2", 64, 64, 2, 64) && ok;
        ok = run_transpose_concat(device, "c400t400h1", 400, 400, 1, 400) && ok;
        ok = run_transpose_concat(device, "c400t400h1pad", 400, 400, 1,
                                  416) && ok;
        if (!ok) return 1;
        std::printf("RK3588 layout tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 layout test failed: %s\n", error.what());
        return 1;
    }
}
