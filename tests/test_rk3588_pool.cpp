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

using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::MaxPool2dAttrs;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

float quant(float v) {
    // Values are generated from small integers so they are exact in FP16.
    return v;
}

bool run_pool(Device& device, const char* name, unsigned h, unsigned w,
              unsigned c, unsigned k, unsigned s, unsigned p) {
    const unsigned hout = (h + 2 * p - k) / s + 1;
    const unsigned wout = (w + 2 * p - k) / s + 1;
    const std::size_t elems = static_cast<std::size_t>(c) * h * w;
    std::vector<float> in(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        in[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
    }
    Tensor ti = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor to = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(hout),
               static_cast<int>(wout)}));
    device.write_feature(ti, in);
    MaxPool2dAttrs attrs;
    attrs.kernel_h = attrs.kernel_w = k;
    attrs.stride_h = attrs.stride_w = s;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = p;
    Program program(device);
    program.max_pool2d(ti, to, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(to);
    int mismatches = 0;
    for (unsigned ch = 0; ch < c; ++ch) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                float best = -1e30f;
                for (unsigned ky = 0; ky < k; ++ky) {
                    for (unsigned kx = 0; kx < k; ++kx) {
                        const int iy = static_cast<int>(oy * s + ky) -
                                       static_cast<int>(p);
                        const int ix = static_cast<int>(ox * s + kx) -
                                       static_cast<int>(p);
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                            ix >= static_cast<int>(w)) continue;
                        const float v =
                            in[(static_cast<std::size_t>(ch) * h +
                                static_cast<unsigned>(iy)) * w +
                               static_cast<unsigned>(ix)];
                        if (v > best) best = v;
                    }
                }
                const std::size_t oi =
                    (static_cast<std::size_t>(ch) * hout + oy) * wout + ox;
                if (std::fabs(got[oi] - best) > 0.0f) ++mismatches;
            }
        }
    }
    std::printf("RK3588 pool %-10s (%ux%ux%u k%u s%u p%u): %d/%zu mismatches\n",
                name, h, w, c, k, s, p, mismatches,
                static_cast<std::size_t>(c) * hout * wout);
    return mismatches == 0;
}

bool run_upsample(Device& device, const char* name, unsigned h, unsigned w,
                  unsigned c) {
    const std::size_t elems = static_cast<std::size_t>(c) * h * w;
    std::vector<float> in(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        in[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
    }
    Tensor ti = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor to = device.create_feature_tensor(
        Shape({static_cast<int>(c), static_cast<int>(h * 2),
               static_cast<int>(w * 2)}));
    device.write_feature(ti, in);
    Program program(device);
    program.upsample2x(ti, to);
    program.submit();
    const std::vector<float> got = device.read_feature(to);
    int mismatches = 0;
    for (unsigned ch = 0; ch < c; ++ch) {
        for (unsigned y = 0; y < h * 2; ++y) {
            for (unsigned x = 0; x < w * 2; ++x) {
                const float expected =
                    in[(static_cast<std::size_t>(ch) * h + y / 2) * w + x / 2];
                const std::size_t oi =
                    (static_cast<std::size_t>(ch) * h * 2 + y) * w * 2 + x;
                if (std::fabs(got[oi] - expected) > 0.0f) ++mismatches;
            }
        }
    }
    std::printf("RK3588 upsample %-8s (%ux%ux%u): %d/%zu mismatches\n", name,
                h, w, c, mismatches,
                static_cast<std::size_t>(c) * h * 2 * w * 2);
    return mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        (void)argc;
        (void)argv;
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
        ok = run_pool(device, "p8", 8, 8, 32, 5, 1, 2) && ok;
        ok = run_pool(device, "p20", 20, 20, 64, 5, 1, 2) && ok;
        ok = run_pool(device, "p3", 12, 12, 32, 3, 1, 1) && ok;
        ok = run_upsample(device, "u4", 4, 4, 32) && ok;
        ok = run_upsample(device, "u6x8", 6, 8, 16) && ok;
        ok = run_upsample(device, "u20", 20, 20, 64) && ok;
        if (!ok) return 1;
        std::printf("RK3588 pool/upsample tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 pool/upsample test failed: %s\n",
                     error.what());
        return 1;
    }
}
