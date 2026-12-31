#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "arch/fp16.hpp"
#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

using rknpu::Buffer;
using rknpu::Conv2dAttrs;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

float quant(float value) {
    return rknpu::arch::f16_to_f32(rknpu::arch::f32_to_f16(value));
}

float sample_in(std::size_t i) {
    return quant(static_cast<float>((i * 37u + 11u) % 101u) / 32.0f - 1.5f);
}

float sample_w(std::size_t i) {
    return quant(static_cast<float>((i * 53u + 7u) % 37u) / 256.0f - 0.0625f);
}

float silu_ref(float x) {
    return x / (1.0f + std::exp(-x));
}

const char* g_filter = nullptr;

bool run_case(Device& device, const char* name, unsigned h, unsigned w,
              unsigned cin, unsigned cout, unsigned k, unsigned stride,
              unsigned pad, bool depthwise, bool silu, bool compact_c3,
              bool host_api = false, unsigned core_limit = 0) {
    if (g_filter != nullptr && std::strcmp(g_filter, name) != 0) return true;
    const unsigned hout = (h + 2 * pad - k) / stride + 1;
    const unsigned wout = (w + 2 * pad - k) / stride + 1;
    const std::size_t in_elems = static_cast<std::size_t>(cin) * h * w;
    const std::size_t w_elems =
        depthwise ? static_cast<std::size_t>(cin) * k * k
                  : static_cast<std::size_t>(cout) * cin * k * k;
    const std::size_t out_elems =
        static_cast<std::size_t>(cout) * hout * wout;
    std::vector<float> in(in_elems);
    std::vector<float> wt(w_elems);
    std::vector<float> bias(cout);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) wt[i] = sample_w(i);
    for (unsigned i = 0; i < cout; ++i) {
        bias[i] = quant(0.03125f * static_cast<float>(i % 5u) - 0.0625f);
    }

    Buffer wb;
    if (host_api) {
        // Program::conv2d receives the FP32 weights and bias directly.
    } else if (compact_c3) {
        const auto packed = device.pack_conv_weight_c3_fp16(wt, cout, k);
        wb = device.allocate(packed.size() * 2u);
        wb.write(packed.data(), packed.size() * 2u);
    } else if (depthwise) {
        const auto packed = device.pack_depthwise_weight_fp16(wt, cin, k);
        wb = device.allocate(packed.size() * 2u);
        wb.write(packed.data(), packed.size() * 2u);
    } else {
        const auto packed = device.pack_conv_weight_fp16(wt, cout, cin, k);
        wb = device.allocate(packed.size() * 2u);
        wb.write(packed.data(), packed.size() * 2u);
    }
    Buffer bias_buf = device.allocate(cout * sizeof(float));
    bias_buf.write(bias.data(), cout * sizeof(float));

    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(cout), static_cast<int>(hout),
               static_cast<int>(wout)}));
    Conv2dAttrs attrs;
    attrs.kernel = k;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.depthwise = depthwise;
    attrs.silu = silu;
    Program program(device);
    if (core_limit != 0) program.set_core_limit(core_limit);
    if (compact_c3) {
        const auto compact = device.pack_compact_c3_nchw_fp16(in, h, w);
        const std::size_t compact_bytes = device.compact_c3_storage_bytes(h, w);
        if (compact.size() * 2u != compact_bytes) {
            std::printf("%s compact C3 storage query mismatch: got %zu expected %zu\n",
                        name, compact_bytes, compact.size() * 2u);
            return false;
        }
        Buffer ib = device.allocate(compact_bytes);
        ib.write(compact.data(), compact.size() * 2u);
        program.conv2d_compact_c3(ib, h, w, wb, bias_buf, out, attrs);
    } else {
        Tensor input = device.create_feature_tensor(
            Shape({static_cast<int>(cin), static_cast<int>(h),
                   static_cast<int>(w)}));
        device.write_feature(input, in);
        if (host_api) {
            program.conv2d(input, wt, bias, out, attrs);
        } else {
            program.conv2d(input, wb, bias_buf, out, attrs);
        }
    }
    program.submit();
    const std::vector<float> got = device.read_feature(out);

    double max_err = 0.0;
    int mismatches = 0;
    for (unsigned n = 0; n < cout; ++n) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                float acc = 0.0f;
                const unsigned groups = depthwise ? 1u : 1u;
                if (depthwise) {
                    for (unsigned ky = 0; ky < k; ++ky) {
                        for (unsigned kx = 0; kx < k; ++kx) {
                            const int iy = static_cast<int>(oy * stride + ky) -
                                           static_cast<int>(pad);
                            const int ix = static_cast<int>(ox * stride + kx) -
                                           static_cast<int>(pad);
                            if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                                ix >= static_cast<int>(w)) continue;
                            const std::size_t ii =
                                (static_cast<std::size_t>(n) * h +
                                 static_cast<unsigned>(iy)) * w +
                                static_cast<unsigned>(ix);
                            const std::size_t wi =
                                (static_cast<std::size_t>(n) * k + ky) * k + kx;
                            acc += in[ii] * wt[wi];
                        }
                    }
                } else {
                    for (unsigned c = 0; c < cin; ++c) {
                        for (unsigned ky = 0; ky < k; ++ky) {
                            for (unsigned kx = 0; kx < k; ++kx) {
                                const int iy = static_cast<int>(oy * stride + ky) -
                                               static_cast<int>(pad);
                                const int ix = static_cast<int>(ox * stride + kx) -
                                               static_cast<int>(pad);
                                if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                                    ix >= static_cast<int>(w)) continue;
                                const std::size_t ii =
                                    (static_cast<std::size_t>(c) * h +
                                     static_cast<unsigned>(iy)) * w +
                                    static_cast<unsigned>(ix);
                                const std::size_t wi =
                                    ((static_cast<std::size_t>(n) * cin + c) * k +
                                     ky) * k + kx;
                                acc += in[ii] * wt[wi];
                            }
                        }
                    }
                }
                (void)groups;
                acc += bias[n];
                if (silu) acc = silu_ref(acc);
                const std::size_t oi =
                    (static_cast<std::size_t>(n) * hout + oy) * wout + ox;
                const float expected = quant(acc);
                const float error = std::fabs(got[oi] - expected);
                if (error > max_err) max_err = error;
                const float tol = silu ? 0.05f + 0.05f * std::fabs(expected)
                                       : 0.02f + 0.02f * std::fabs(expected);
                if (error > tol) {
                    if (mismatches < 4) {
                        std::printf("%s mismatch n%u y%u x%u: got %g expected %g\n",
                                    name, n, oy, ox, got[oi], expected);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("RK3588 conv %-12s (%ux%ux%u->%u k%u s%u p%u%s%s%s): %d/%zu mismatches, max error %g\n",
                name, h, w, cin, cout, k, stride, pad, depthwise ? " dw" : "",
                silu ? " silu" : "", compact_c3 ? " c3" : "", mismatches,
                out_elems, max_err);
    return mismatches == 0;
}

bool run_lut_reuse_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 8, W = 8, K = 3;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w_elems =
        static_cast<std::size_t>(N) * C * K * K;
    std::vector<float> in(in_elems), wt(w_elems), bias(N);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) wt[i] = sample_w(i);
    for (unsigned i = 0; i < N; ++i)
        bias[i] = quant(0.03125f * static_cast<float>(i % 5u) - 0.0625f);
    const auto packed = device.pack_conv_weight_fp16(wt, N, C, K);
    Buffer wb = device.allocate(packed.size() * 2u);
    wb.write(packed.data(), packed.size() * 2u);
    Buffer bb = device.allocate(N * sizeof(float));
    bb.write(bias.data(), N * sizeof(float));
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H),
               static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor mid = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Tensor out_chain = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Tensor mid_ref = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Tensor out_ref = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = 1;
    attrs.silu = true;

    // Two serial SiLU convolutions in one Program: the second can reuse the
    // LUT table loaded by the first instead of emitting another loader.
    Program chain(device);
    chain.conv2d(input, wb, bb, mid, attrs);
    chain.conv2d(mid, wb, bb, out_chain, attrs);
    chain.submit();

    Program p1(device);
    p1.conv2d(input, wb, bb, mid_ref, attrs);
    p1.submit();
    Program p2(device);
    p2.conv2d(mid_ref, wb, bb, out_ref, attrs);
    p2.submit();

    const std::vector<float> got = device.read_feature(out_chain);
    const std::vector<float> ref = device.read_feature(out_ref);
    float max_diff = 0.0f;
    int mismatches = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - ref[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 1e-4f) {
            if (mismatches < 4)
                std::printf("lut reuse mismatch %zu: got %g ref %g\n",
                            i, got[i], ref[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv lut reuse chain (two SiLU convs): %d/%zu mismatches, max diff %g\n",
                mismatches, got.size(), max_diff);
    return mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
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
        if (argc > 1) g_filter = argv[1];
        bool ok = true;
        ok = run_case(device, "c16k3", 8, 8, 16, 16, 3, 1, 1, false, false, false) && ok;
        ok = run_case(device, "c32k1", 8, 8, 32, 16, 1, 1, 0, false, false, false) && ok;
        ok = run_case(device, "s2p1", 12, 12, 16, 32, 3, 2, 1, false, false, false) && ok;
        ok = run_case(device, "banded", 128, 128, 16, 16, 3, 1, 1, false, false, false) && ok;
        ok = run_case(device, "silu", 16, 20, 32, 32, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "banded_silu", 48, 48, 64, 32, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "dw", 16, 16, 32, 32, 3, 1, 1, true, false, false) && ok;
        ok = run_case(device, "dw_silu", 16, 16, 32, 32, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "c3", 16, 16, 3, 16, 3, 1, 1, false, true, true) && ok;
        ok = run_case(device, "c80n80", 20, 20, 80, 80, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c512n64", 20, 20, 512, 64, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c512n256_k1", 20, 20, 512, 256, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c256n256", 20, 20, 256, 256, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "raw_dense_silu", 20, 20, 16, 32, 3, 1, 1, false, true, false, true) && ok;
        ok = run_case(device, "raw_dw_silu", 20, 20, 16, 16, 3, 1, 1, true, true, false, true) && ok;
        ok = run_case(device, "raw_tiled_silu", 32, 72, 256, 16, 3, 2, 1, false, true, false, true) && ok;
        ok = run_case(device, "raw_tiled", 32, 72, 256, 16, 3, 2, 1, false, false, false, true) && ok;
        ok = run_case(device, "raw_chan_tiled_silu", 4, 36, 768, 16, 3, 1, 1, false, true, false, true) && ok;
        ok = run_case(device, "raw_chan_tiled", 4, 36, 768, 16, 3, 1, 1, false, false, false, true) && ok;
        ok = run_case(device, "dw80", 20, 20, 80, 80, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "dw80_nosilu", 20, 20, 80, 80, 3, 1, 1, true, false, false) && ok;
        ok = run_case(device, "dw80_40", 40, 40, 80, 80, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "dw80h80", 80, 80, 80, 80, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "dw96_tile_band1", 100, 20, 96, 96, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "c80h80", 80, 80, 80, 80, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c64n64h80", 80, 80, 64, 64, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c64n64h40", 40, 40, 64, 64, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c64n64h100w80", 100, 80, 64, 64, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c16n32h80", 80, 80, 16, 32, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c32n32h80", 80, 80, 32, 32, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c128n256_40", 40, 40, 128, 256, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "k1_qk", 20, 20, 32, 400, 1, 1, 0, false, false, false) && ok;
        ok = run_case(device, "k1_c128n256_20", 20, 20, 128, 256, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c128n64_40", 40, 40, 128, 64, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c128n80_40", 40, 40, 128, 80, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c96n64h80", 80, 80, 96, 64, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c32n32h160", 160, 160, 32, 32, 3, 1, 1, false, true, false) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "lut_reuse") == 0)
            ok = run_lut_reuse_case(device) && ok;
        ok = run_case(device, "c16n16h160", 160, 160, 16, 16, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c16n32h160", 160, 80, 16, 32, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c16n16h80", 160, 80, 16, 16, 1, 1, 0, false, true, false) && ok;
        ok = run_case(device, "c128n256_s2", 40, 40, 128, 256, 3, 2, 1, false, true, false) && ok;
        ok = run_case(device, "c128n256_s2_2core", 40, 40, 128, 256, 3, 2, 1, false, true, false, false, 2) && ok;
        ok = run_case(device, "n4", 8, 8, 16, 4, 1, 1, 0, false, false, false) && ok;
        ok = run_case(device, "n8", 8, 8, 16, 8, 3, 1, 1, false, false, false) && ok;
        ok = run_case(device, "n8_silu", 8, 8, 16, 8, 3, 1, 1, false, true, false) && ok;
        ok = run_case(device, "c3_s2_w16", 20, 16, 3, 16, 3, 2, 1, false, true, true) && ok;
        ok = run_case(device, "c3_s2_w16s1", 16, 16, 3, 16, 3, 2, 1, false, false, true) && ok;
        ok = run_case(device, "c3_banded", 128, 128, 3, 16, 3, 1, 1, false, true, true) && ok;
        if (!ok) return 1;
        std::printf("RK3588 conv tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 conv test failed: %s\n", error.what());
        return 1;
    }
}
