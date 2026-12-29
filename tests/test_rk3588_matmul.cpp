#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "arch/fp16.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

using rknpu::Buffer;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;
using rknpu::TensorInfo;

bool run_case(Device& device, const char* name, unsigned m, unsigned k,
              unsigned n, bool a_native, unsigned core_limit = 0) {
    std::vector<float> a(static_cast<std::size_t>(m) * k);
    std::vector<float> b(static_cast<std::size_t>(k) * n);
    for (unsigned mm = 0; mm < m; ++mm) {
        for (unsigned kk = 0; kk < k; ++kk) {
            a[static_cast<std::size_t>(mm) * k + kk] =
                (static_cast<float>((mm * 3u + kk * 5u) % 7u) - 3.0f) * 0.25f;
        }
    }
    for (unsigned kk = 0; kk < k; ++kk) {
        for (unsigned nn = 0; nn < n; ++nn) {
            b[static_cast<std::size_t>(kk) * n + nn] =
                (static_cast<float>((kk * 5u + nn * 3u) % 11u) - 5.0f) * 0.125f;
        }
    }

    const std::vector<std::uint16_t> b_packed =
        device.pack_matmul_weight_fp16(b, k, n);
    Buffer native_b = device.allocate(b_packed.size() * sizeof(std::uint16_t));
    native_b.write(b_packed.data(), b_packed.size() * sizeof(std::uint16_t));

    Tensor output = device.create_feature_tensor(Shape(
        {static_cast<int>(n), static_cast<int>(m), 1}));
    Program program(device);
    if (core_limit != 0) {
        program.set_core_limit(core_limit);
    }
    if (a_native) {
        // A Feature [C=K][H=M][W=1] carries A[m,k] at feature[k][m].
        Tensor a_feature = device.create_feature_tensor(Shape(
            {static_cast<int>(k), static_cast<int>(m), 1}));
        std::vector<float> a_nchw(static_cast<std::size_t>(k) * m);
        for (unsigned kk = 0; kk < k; ++kk) {
            for (unsigned mm = 0; mm < m; ++mm) {
                a_nchw[static_cast<std::size_t>(kk) * m + mm] =
                    a[static_cast<std::size_t>(mm) * k + kk];
            }
        }
        device.write_feature(a_feature, a_nchw);
        program.matmul_native_a(a_feature, native_b, output);
    } else {
        Tensor a_tensor = device.create_tensor(TensorInfo{
            Shape({static_cast<int>(m), static_cast<int>(k)}),
            rknpu::DType::Float16});
        std::vector<std::uint16_t> a_bits(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            a_bits[i] = rknpu::arch::f32_to_f16(a[i]);
        }
        device.write(a_tensor, a_bits.data());
        program.matmul_normal_a(a_tensor, native_b, output);
    }
    program.submit();

    const std::vector<float> got = device.read_feature(output);
    int mismatches = 0;
    float max_error = 0.0f;
    for (unsigned mm = 0; mm < m; ++mm) {
        for (unsigned nn = 0; nn < n; ++nn) {
            float expected = 0.0f;
            for (unsigned kk = 0; kk < k; ++kk) {
                expected += a[static_cast<std::size_t>(mm) * k + kk] *
                            b[static_cast<std::size_t>(kk) * n + nn];
            }
            const float actual =
                got[static_cast<std::size_t>(nn) * m + mm];
            const float error = std::fabs(actual - expected);
            if (error > max_error) max_error = error;
            if (error > 2e-3f + 5e-3f * std::fabs(expected)) {
                if (mismatches < 4) {
                    std::printf("%s mismatch [%u,%u]: got %g expected %g\n",
                                name, mm, nn, actual, expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 FP16 MatMul %s (%ux%ux%u, %s A): %d/%u mismatches, "
                "max error %g\n",
                name, m, k, n, a_native ? "native" : "normal", mismatches,
                m * n, max_error);
    return mismatches == 0;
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
            skipped != 0) {
            return skipped;
        }
        bool ok = true;
        ok = run_case(device, "normal", 40, 64, 64, false) && ok;
        ok = run_case(device, "native", 40, 64, 64, true) && ok;
        ok = run_case(device, "normal_tiled", 1050, 64, 32, false) && ok;
        ok = run_case(device, "native_tiled", 1050, 64, 32, true) && ok;
        // M=3000 with K=64 splits into three M tiles; the RK3588 scheduler
        // spreads them over the three NPU cores by default.
        ok = run_case(device, "normal_multicore", 3000, 64, 32, false) && ok;
        ok = run_case(device, "native_multicore", 3000, 64, 32, true) && ok;
        ok = run_case(device, "normal_multicore_1core", 3000, 64, 32, false, 1) && ok;
        ok = run_case(device, "normal_multicore_2core", 3000, 64, 32, false, 2) && ok;
        ok = run_case(device, "qk_n400", 400, 32, 400, true) && ok;
        ok = run_case(device, "pv_k400", 400, 400, 64, true) && ok;
        if (!ok) return 1;
        std::printf("RK3588 FP16 MatMul tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 MatMul test failed: %s\n", error.what());
        return 1;
    }
}
