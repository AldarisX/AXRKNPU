#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "arch/fp16.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

bool run_case(Device& device, const char* name, unsigned c, unsigned h,
              float scale, unsigned core_limit = 0, bool fuse_shift = false) {
    const std::size_t elements = static_cast<std::size_t>(c) * h;
    std::vector<float> input(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        input[i] = rknpu::arch::f16_to_f32(rknpu::arch::f32_to_f16(
            static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f));
    }
    Tensor tin = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(h), 1}));
    Tensor tout = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(h), 1}));
    device.write_feature(tin, input);
    Program program(device);
    if (core_limit != 0) program.set_core_limit(core_limit);
    program.softmax(tin, tout, scale, fuse_shift);
    program.submit();
    const std::vector<float> got = device.read_feature(tout);
    int mismatches = 0;
    double max_err = 0.0;
    for (unsigned ch = 0; ch < c; ++ch) {
        double maxv = -1e30;
        for (unsigned y = 0; y < h; ++y) {
            maxv = std::max(maxv, static_cast<double>(input[ch * h + y]) * scale);
        }
        double sum = 0.0;
        for (unsigned y = 0; y < h; ++y) {
            sum += std::exp(static_cast<double>(input[ch * h + y]) * scale - maxv);
        }
        for (unsigned y = 0; y < h; ++y) {
            const double expected =
                std::exp(static_cast<double>(input[ch * h + y]) * scale - maxv) / sum;
            const double err = std::fabs(got[ch * h + y] - expected);
            if (err > max_err) max_err = err;
            if (err > 5e-3) {
                if (mismatches < 4) {
                    std::printf("%s mismatch c%u y%u: got %g expected %g\n",
                                name, ch, y, got[ch * h + y], expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 Softmax %s (C=%u H=%u scale=%g): %d/%zu mismatches, "
                "max error %g\n",
                name, c, h, scale, mismatches, elements, max_err);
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
            skipped != 0) return skipped;
        bool ok = true;
        ok = run_case(device, "c16h4", 16, 4, 1.0f) && ok;
        ok = run_case(device, "c16h8", 16, 8, 1.0f) && ok;
        ok = run_case(device, "c16h12", 16, 12, 1.0f) && ok;
        ok = run_case(device, "c16h20", 16, 20, 1.0f) && ok;
        ok = run_case(device, "c32h20s", 32, 20, 0.5f) && ok;
        ok = run_case(device, "attn_c400h400", 400, 400, 0.176777f) && ok;
        ok = run_case(device, "attn_c400h400_scale2", 400, 400, 2.0f) && ok;
        ok = run_case(device, "attn_c400h400_2core", 400, 400, 0.176777f, 2) && ok;
        ok = run_case(device, "attn_c400h400_fused", 400, 400, 0.176777f, 0, true) && ok;
        ok = run_case(device, "attn_c400h400_fused_scale2", 400, 400, 2.0f, 0, true) && ok;
        ok = run_case(device, "attn_c400h400_fused_2core", 400, 400, 0.176777f, 2, true) && ok;
        ok = run_case(device, "attn_c256h400", 256, 400, 0.176777f) && ok;
        ok = run_case(device, "attn_c256h400_fused", 256, 400, 0.176777f, 0, true) && ok;
        ok = run_case(device, "attn_c368h400", 368, 400, 0.176777f) && ok;
        ok = run_case(device, "attn_c368h400_fused", 368, 400, 0.176777f, 0, true) && ok;
        // Fused plans whose max/sum stage count differs from H=400.
        ok = run_case(device, "attn_c96h16_fused", 96, 16, 0.176777f, 0, true) && ok;
        ok = run_case(device, "attn_c96h20_fused", 96, 20, 0.176777f, 0, true) && ok;
        if (!ok) return 1;
        std::printf("RK3588 Softmax tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 Softmax test failed: %s\n", error.what());
        return 1;
    }
}
