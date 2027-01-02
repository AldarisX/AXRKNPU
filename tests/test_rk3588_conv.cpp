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
              bool host_api = false, unsigned core_limit = 0,
              bool direct_offset = false, bool direct_mid = false) {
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
    std::vector<float> bias_host = bias;
    if (compact_c3 && direct_offset) {
        // The raw compact C=3 API takes already-shifted bias values; the
        // host-weight API applies the shift internally.
        const float shift = device.conv_silu_bias_shift();
        for (float& v : bias_host) v += shift;
    }
    if (depthwise && cout % 32u == 24u) {
        // The padded 32-channel tail tile reads align32(C) bias values.
        bias_host.resize(((cout + 31u) / 32u) * 32u, 0.0f);
    }
    Buffer bias_buf = device.allocate(bias_host.size() * sizeof(float));
    bias_buf.write(bias_host.data(), bias_host.size() * sizeof(float));

    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(cout), static_cast<int>(hout),
               static_cast<int>(wout)}));
    Conv2dAttrs attrs;
    attrs.kernel = k;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.depthwise = depthwise;
    attrs.silu = silu;
    attrs.silu_direct_offset = direct_offset;
    attrs.silu_direct_mid = direct_mid;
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
                if (silu && direct_offset) acc += rknpu::kSiluDirectOutputOffset;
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

bool run_direct_offset_bias_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 4, W = 4, K = 1;
    std::vector<float> in(static_cast<std::size_t>(C) * H * W, 0.0f);
    std::vector<float> wt(static_cast<std::size_t>(N) * C * K * K, 0.0f);
    const float bias_values[N] = {
        -80.0f, -40.0f, -20.0f, -10.0f, -2.0f, -1.0f, -0.1f, -0.01f,
        0.0f, 0.00125f, 0.01f, 0.1f, 1.0f, 5.0f, 8.5f, 30.0f};
    std::vector<float> bias(bias_values, bias_values + N);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H),
               static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.silu = true;
    attrs.silu_direct_offset = true;
    Program program(device);
    program.conv2d(input, wt, bias, out, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    double max_err = 0.0;
    const std::size_t pixels = static_cast<std::size_t>(H) * W;
    for (unsigned n = 0; n < N; ++n) {
        const float expected =
            quant(silu_ref(bias[n]) + rknpu::kSiluDirectOutputOffset);
        for (std::size_t p = 0; p < pixels; ++p) {
            const float error = std::fabs(got[n * pixels + p] - expected);
            if (error > max_err) max_err = error;
            const float tol = 0.01f + 0.01f * std::fabs(expected);
            if (error > tol) {
                if (mismatches < 8) {
                    std::printf("direct-offset silu mismatch n%u p%zu: got %g expected %g\n",
                                n, p, got[n * pixels + p], expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 conv direct-offset silu bias sweep (16 channels, [-80,30]): %d/%zu mismatches, max error %g\n",
                mismatches, got.size(), max_err);
    return mismatches == 0;
}

bool run_direct_offset_wide_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 4, W = 4, K = 1;
    std::vector<float> in((size_t)C * H * W, 0.0f);
    std::vector<float> wt((size_t)N * C * K * K, 0.0f);
    const float bias_values[N] = {
        -1000.0f, -80.0f, 8.0f, 30.0f, 40.0f, 60.0f, 64.0f, 70.0f,
        100.0f, 120.0f, 150.0f, 180.0f, 200.0f, 220.0f, 250.0f, 300.0f};
    std::vector<float> bias(bias_values, bias_values + N);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H),
               static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.silu = true;
    attrs.silu_direct_offset = true;
    attrs.silu_direct_wide = true;
    Program program(device);
    program.conv2d(input, wt, bias, out, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    double max_err = 0.0;
    const std::size_t pixels = static_cast<std::size_t>(H) * W;
    for (unsigned n = 0; n < N; ++n) {
        float expected = silu_ref(bias[n]) + rknpu::kSiluDirectOutputOffset;
        if (expected > 255.99f) expected = 255.99f;  // wide LUT saturation
        expected = quant(expected);
        for (std::size_t p = 0; p < pixels; ++p) {
            const float error = std::fabs(got[n * pixels + p] - expected);
            if (error > max_err) max_err = error;
            const float tol = 0.01f + 0.01f * std::fabs(expected);
            if (error > tol) {
                if (mismatches < 8) {
                    std::printf("wide direct-offset silu mismatch n%u p%zu: got %g expected %g\n",
                                n, p, got[n * pixels + p], expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 conv wide direct-offset silu bias sweep (0..300): %d/%zu mismatches, max error %g\n",
                mismatches, got.size(), max_err);
    return mismatches == 0;
}

bool run_direct_offset_q6_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 4, W = 4, K = 1;
    std::vector<float> in((size_t)C * H * W, 0.0f);
    std::vector<float> wt((size_t)N * C * K * K, 0.0f);
    const float bias_values[N] = {
        -1000.0f, -80.0f, 8.0f, 30.0f, 64.0f, 126.0f, 128.0f, 252.0f,
        256.0f, 300.0f, 400.0f, 500.0f, 650.0f, 800.0f, 950.0f, 1000.0f};
    std::vector<float> bias(bias_values, bias_values + N);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H),
               static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.silu = true;
    attrs.silu_direct_offset = true;
    attrs.silu_direct_q6 = true;
    Program program(device);
    program.conv2d(input, wt, bias, out, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    double max_err = 0.0;
    const std::size_t pixels = static_cast<std::size_t>(H) * W;
    for (unsigned n = 0; n < N; ++n) {
        float expected = silu_ref(bias[n]) + rknpu::kSiluDirectOutputOffset;
        if (expected > 1023.98f) expected = 1023.98f;  // Q6 LUT saturation
        expected = quant(expected);
        for (std::size_t p = 0; p < pixels; ++p) {
            const float error = std::fabs(got[n * pixels + p] - expected);
            if (error > max_err) max_err = error;
            const float tol = 0.02f + 0.02f * std::fabs(expected);
            if (error > tol) {
                if (mismatches < 8) {
                    std::printf("Q6 direct-offset silu mismatch n%u p%zu: got %g expected %g\n",
                                n, p, got[n * pixels + p], expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 conv Q6 direct-offset silu bias sweep (0..1000): %d/%zu mismatches, max error %g\n",
                mismatches, got.size(), max_err);
    return mismatches == 0;
}

bool run_direct_offset_mid_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 4, W = 4, K = 1;
    std::vector<float> in((size_t)C * H * W, 0.0f);
    std::vector<float> wt((size_t)N * C * K * K, 0.0f);
    const float bias_values[N] = {
        -1000.0f, -80.0f, 8.0f, 30.0f, 40.0f, 60.0f, 64.0f, 70.0f,
        80.0f, 90.0f, 100.0f, 110.0f, 120.0f, 127.0f, 128.0f, 150.0f};
    std::vector<float> bias(bias_values, bias_values + N);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H),
               static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H),
               static_cast<int>(W)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.silu = true;
    attrs.silu_direct_offset = true;
    attrs.silu_direct_mid = true;
    Program program(device);
    program.conv2d(input, wt, bias, out, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    double max_err = 0.0;
    const std::size_t pixels = static_cast<std::size_t>(H) * W;
    for (unsigned n = 0; n < N; ++n) {
        float expected = silu_ref(bias[n]) + rknpu::kSiluDirectOutputOffset;
        if (expected > 127.99f) expected = 127.99f;  // Q9 mid LUT saturation
        expected = quant(expected);
        for (std::size_t p = 0; p < pixels; ++p) {
            const float error = std::fabs(got[n * pixels + p] - expected);
            if (error > max_err) max_err = error;
            const float tol = 0.01f + 0.01f * std::fabs(expected);
            if (error > tol) {
                if (mismatches < 8) {
                    std::printf("mid direct-offset silu mismatch n%u p%zu: got %g expected %g\n",
                                n, p, got[n * pixels + p], expected);
                }
                ++mismatches;
            }
        }
    }
    std::printf("RK3588 conv mid direct-offset silu bias sweep (0..150): %d/%zu mismatches, max error %g\n",
                mismatches, got.size(), max_err);
    return mismatches == 0;
}

bool run_direct_offset_chain_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 8, W = 8;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w_elems = static_cast<std::size_t>(N) * C;
    std::vector<float> in(in_elems), w1(w_elems), w2(w_elems), b1(N), b2(N);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) {
        w1[i] = sample_w(i);
        w2[i] = sample_w(i + 131u);
    }
    for (unsigned i = 0; i < N; ++i) {
        b1[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
        b2[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    }
    // Consumer bias correction: output of conv1 is SiLU(x)+offset.
    std::vector<float> b2_adj(N);
    for (unsigned o = 0; o < N; ++o) {
        double sum = 0.0;
        for (unsigned c = 0; c < C; ++c) sum += w2[o * C + c];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(sum);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor mid_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor mid_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a1;
    a1.kernel = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    Conv2dAttrs a2;
    a2.kernel = 1;
    Program pd(device);
    pd.conv2d(input, w1, b1, mid_d, a1d);
    pd.conv2d(mid_d, w2, b2_adj, out_d, a2);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w1, b1, mid_r, a1);
    pr.conv2d(mid_r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.01f) {
            if (mismatches < 8)
                std::printf("direct-offset chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset chain (SiLU+offset -> conv bias adjusted): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_chain3_case(Device& device) {
    constexpr unsigned C = 80, N = 80, H = 8, W = 8, K = 3;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w_elems = static_cast<std::size_t>(N) * C * K * K;
    std::vector<float> in(in_elems), w1(w_elems), w2(w_elems), b1(N), b2(N);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) {
        w1[i] = sample_w(i);
        w2[i] = sample_w(i + 733u);
    }
    for (unsigned i = 0; i < N; ++i) {
        b1[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
        b2[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    }
    std::vector<float> b2_adj(N);
    for (unsigned o = 0; o < N; ++o) {
        double sum = 0.0;
        const std::size_t base = static_cast<std::size_t>(o) * C * K * K;
        for (std::size_t z = 0; z < static_cast<std::size_t>(C) * K * K; ++z)
            sum += w2[base + z];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(sum);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor mid_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor mid_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a1;
    a1.kernel = K;
    a1.pad_top = a1.pad_bottom = a1.pad_left = a1.pad_right = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    Conv2dAttrs a2;
    a2.kernel = K;
    a2.pad_top = a2.pad_bottom = a2.pad_left = a2.pad_right = 1;
    a2.silu = true;
    Conv2dAttrs a2d = a2;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w1, b1, mid_d, a1d);
    pd.conv2d(mid_d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w1, b1, mid_r, a1);
    pr.conv2d(mid_r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.05f) {
            if (mismatches < 8)
                std::printf("direct-offset 3x3 chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset 3x3 chain (padded SiLU consumer, input_offset): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_chain_mixed_case(Device& device) {
    constexpr unsigned C0 = 64, C1 = 80, C2 = 80, H = 8, W = 8;
    const std::size_t in_elems = static_cast<std::size_t>(C0) * H * W;
    const std::size_t w0_elems = static_cast<std::size_t>(C1) * C0;
    const std::size_t w1_elems = static_cast<std::size_t>(C2) * C1;
    const std::size_t w2_elems = static_cast<std::size_t>(C2) * C1 * 9;
    std::vector<float> in(in_elems), w0(w0_elems), w1(w1_elems), w2(w2_elems);
    std::vector<float> b0(C1), b1(C2), b2(C2);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w0_elems; ++i) w0[i] = sample_w(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i + 211u);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 1511u);
    for (unsigned i = 0; i < C1; ++i) b0[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
    for (unsigned i = 0; i < C2; ++i) {
        b1[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
        b2[i] = quant(0.01f * static_cast<float>(i % 4u) - 0.015f);
    }
    std::vector<float> b1_adj(C2), b2_adj(C2);
    for (unsigned o = 0; o < C2; ++o) {
        double s1 = 0.0, s2 = 0.0;
        for (unsigned c = 0; c < C1; ++c) {
            s1 += w1[o * C1 + c];
            const std::size_t base = (static_cast<std::size_t>(o) * C1 + c) * 9;
            for (unsigned z = 0; z < 9; ++z) s2 += w2[base + z];
        }
        b1_adj[o] = b1[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s1);
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s2);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C0), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor t1d = device.create_feature_tensor(
        Shape({static_cast<int>(C1), static_cast<int>(H), static_cast<int>(W)}));
    Tensor t2d = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor t1r = device.create_feature_tensor(
        Shape({static_cast<int>(C1), static_cast<int>(H), static_cast<int>(W)}));
    Tensor t2r = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a0;
    a0.kernel = 1;
    a0.silu = true;
    Conv2dAttrs a0d = a0;
    a0d.silu_direct_offset = true;
    Conv2dAttrs a1;
    a1.kernel = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    a1d.input_offset = rknpu::kSiluDirectOutputOffset;
    Conv2dAttrs a2;
    a2.kernel = 3;
    a2.pad_top = a2.pad_bottom = a2.pad_left = a2.pad_right = 1;
    Conv2dAttrs a2d = a2;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w0, b0, t1d, a0d);
    pd.conv2d(t1d, w1, b1_adj, t2d, a1d);
    pd.conv2d(t2d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w0, b0, t1r, a0);
    pr.conv2d(t1r, w1, b1, t2r, a1);
    pr.conv2d(t2r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.05f) {
            if (mismatches < 8)
                std::printf("direct-offset mixed chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset mixed chain (1x1 direct -> 1x1 direct+offset -> 3x3 padded): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_cv3_chain_case(Device& device) {
    constexpr unsigned C0 = 64, C1 = 80, C2 = 80, C3 = 80, H = 80, W = 80;
    const std::size_t in_elems = static_cast<std::size_t>(C0) * H * W;
    const std::size_t w0_elems = static_cast<std::size_t>(C0) * C0 * 9;
    const std::size_t w1_elems = static_cast<std::size_t>(C1) * C0;
    const std::size_t w2_elems = static_cast<std::size_t>(C2) * C1 * 9;
    const std::size_t w3_elems = static_cast<std::size_t>(C3) * C2;
    std::vector<float> in(in_elems), w0(w0_elems), w1(w1_elems), w2(w2_elems), w3(w3_elems);
    std::vector<float> b0(C0), b1(C1), b2(C2), b3(C3);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w0_elems; ++i) w0[i] = sample_w(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i + 211u);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 1511u);
    for (std::size_t i = 0; i < w3_elems; ++i) w3[i] = sample_w(i + 3511u);
    for (unsigned i = 0; i < C0; ++i) b0[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
    for (unsigned i = 0; i < C1; ++i) b1[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    for (unsigned i = 0; i < C2; ++i) b2[i] = quant(0.01f * static_cast<float>(i % 4u) - 0.015f);
    for (unsigned i = 0; i < C3; ++i) b3[i] = quant(0.012f * static_cast<float>(i % 5u) - 0.018f);
    std::vector<float> b1_adj(C1), b2_adj(C2), b3_adj(C3);
    for (unsigned o = 0; o < C1; ++o) {
        double s = 0.0;
        for (unsigned c = 0; c < C0; ++c) s += w1[o * C0 + c];
        b1_adj[o] = b1[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s);
    }
    for (unsigned o = 0; o < C2; ++o) {
        double s = 0.0;
        const std::size_t base = static_cast<std::size_t>(o) * C1 * 9;
        for (std::size_t z = 0; z < static_cast<std::size_t>(C1) * 9; ++z)
            s += w2[base + z];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s);
    }
    for (unsigned o = 0; o < C3; ++o) {
        double s = 0.0;
        for (unsigned c = 0; c < C2; ++c) s += w3[o * C2 + c];
        b3_adj[o] = b3[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s);
    }
    auto make = [&](int c) {
        return device.create_feature_tensor(
            Shape({c, static_cast<int>(H), static_cast<int>(W)}));
    };
    Tensor input = make((int)C0);
    device.write_feature(input, in);
    Tensor t1d = make((int)C0), t2d = make((int)C1), t3d = make((int)C2), out_d = make((int)C3);
    Tensor t1r = make((int)C0), t2r = make((int)C1), t3r = make((int)C2), out_r = make((int)C3);
    Conv2dAttrs a0, a1, a2, a3;
    a0.kernel = 3; a0.pad_top = a0.pad_bottom = a0.pad_left = a0.pad_right = 1; a0.silu = true;
    a1.kernel = 1; a1.silu = true;
    a2.kernel = 3; a2.pad_top = a2.pad_bottom = a2.pad_left = a2.pad_right = 1; a2.silu = true;
    a3.kernel = 1;
    Conv2dAttrs a0d = a0, a1d = a1, a2d = a2, a3d = a3;
    a0d.silu_direct_offset = true;
    a1d.silu_direct_offset = true;
    a1d.input_offset = rknpu::kSiluDirectOutputOffset;
    a2d.silu_direct_offset = true;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    a3d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w0, b0, t1d, a0d);
    pd.conv2d(t1d, w1, b1_adj, t2d, a1d);
    pd.conv2d(t2d, w2, b2_adj, t3d, a2d);
    pd.conv2d(t3d, w3, b3_adj, out_d, a3d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w0, b0, t1r, a0);
    pr.conv2d(t1r, w1, b1, t2r, a1);
    pr.conv2d(t2r, w2, b2, t3r, a2);
    pr.conv2d(t3r, w3, b3, out_r, a3);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.1f) {
            if (mismatches < 8)
                std::printf("direct-offset cv3 chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset cv3-like chain (3x3 -> 1x1 -> 3x3 -> 1x1, 80x80): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_depthwise_chain_case(Device& device) {
    constexpr unsigned C = 80, H = 8, W = 8, K = 3;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w1_elems = static_cast<std::size_t>(C) * C;
    const std::size_t w2_elems = static_cast<std::size_t>(C) * K * K;
    std::vector<float> in(in_elems), w1(w1_elems), w2(w2_elems), b1(C), b2(C);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 211u);
    for (unsigned i = 0; i < C; ++i) {
        b1[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
        b2[i] = quant(0.01f * static_cast<float>(i % 4u) - 0.015f);
    }
    std::vector<float> b2_adj(C);
    for (unsigned o = 0; o < C; ++o) {
        double s = 0.0;
        for (unsigned z = 0; z < K * K; ++z) s += w2[o * K * K + z];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor t1d = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor t1r = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a1;
    a1.kernel = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    Conv2dAttrs a2;
    a2.kernel = K;
    a2.pad_top = a2.pad_bottom = a2.pad_left = a2.pad_right = 1;
    a2.depthwise = true;
    a2.silu = true;
    Conv2dAttrs a2d = a2;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w1, b1, t1d, a1d);
    pd.conv2d(t1d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w1, b1, t1r, a1);
    pr.conv2d(t1r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.05f) {
            if (mismatches < 8)
                std::printf("direct-offset depthwise chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset dense->depthwise chain (padded SiLU consumer): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_depthwise_direct_chain_case(Device& device) {
    constexpr unsigned C = 80, H = 20, W = 20, K = 3;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w0_elems = static_cast<std::size_t>(C) * C;
    const std::size_t w1_elems = static_cast<std::size_t>(C) * K * K;
    const std::size_t w2_elems = static_cast<std::size_t>(C) * C;
    std::vector<float> in(in_elems), w0(w0_elems), w1(w1_elems), w2(w2_elems);
    std::vector<float> b0(C), b1(C), b2(C);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w0_elems; ++i) w0[i] = sample_w(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i + 211u);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 511u);
    for (unsigned i = 0; i < C; ++i) {
        b0[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
        b1[i] = quant(0.01f * static_cast<float>(i % 4u) - 0.015f);
        b2[i] = quant(0.012f * static_cast<float>(i % 5u) - 0.018f);
    }
    std::vector<float> b1_adj(C), b2_adj(C);
    for (unsigned o = 0; o < C; ++o) {
        double s1 = 0.0;
        for (unsigned z = 0; z < K * K; ++z) s1 += w1[o * K * K + z];
        b1_adj[o] = b1[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s1);
        double s2 = 0.0;
        for (unsigned c = 0; c < C; ++c) s2 += w2[o * C + c];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s2);
    }
    auto make = [&]() {
        return device.create_feature_tensor(
            Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    };
    Tensor input = make();
    device.write_feature(input, in);
    Tensor t1d = make(), t2d = make(), out_d = make();
    Tensor t1r = make(), t2r = make(), out_r = make();
    Conv2dAttrs a0;
    a0.kernel = 1; a0.silu = true;
    Conv2dAttrs a1;
    a1.kernel = K; a1.pad_top = a1.pad_bottom = a1.pad_left = a1.pad_right = 1;
    a1.depthwise = true; a1.silu = true;
    Conv2dAttrs a2;
    a2.kernel = 1;
    Conv2dAttrs a0d = a0, a1d = a1, a2d = a2;
    a0d.silu_direct_offset = true;
    a1d.silu_direct_offset = true;
    a1d.input_offset = rknpu::kSiluDirectOutputOffset;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w0, b0, t1d, a0d);
    pd.conv2d(t1d, w1, b1_adj, t2d, a1d);
    pd.conv2d(t2d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w0, b0, t1r, a0);
    pr.conv2d(t1r, w1, b1, t2r, a1);
    pr.conv2d(t2r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.1f) {
            if (mismatches < 8)
                std::printf("direct-offset depthwise-direct chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset dense->depthwise(direct,silu)->dense chain (20x20): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_cv32_pair_case(Device& device) {
    constexpr unsigned C0 = 256, C1 = 256, C2 = 80, H = 20, W = 20, K = 3;
    const std::size_t in_elems = static_cast<std::size_t>(C0) * H * W;
    const std::size_t w0_elems = static_cast<std::size_t>(C1) * C0 * K * K;
    const std::size_t w1_elems = static_cast<std::size_t>(C2) * C1;
    std::vector<float> in(in_elems), w0(w0_elems), w1(w1_elems), b0(C1), b1(C2);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w0_elems; ++i) w0[i] = sample_w(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i + 311u);
    for (unsigned i = 0; i < C1; ++i) b0[i] = quant(0.012f * static_cast<float>(i % 5u) - 0.018f);
    for (unsigned i = 0; i < C2; ++i) b1[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    std::vector<float> b1_adj(C2);
    for (unsigned o = 0; o < C2; ++o) {
        double s = 0.0;
        for (unsigned c = 0; c < C1; ++c) s += w1[o * C1 + c];
        b1_adj[o] = b1[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(s);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C0), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor t_d = device.create_feature_tensor(
        Shape({static_cast<int>(C1), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor t_r = device.create_feature_tensor(
        Shape({static_cast<int>(C1), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(C2), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a0;
    a0.kernel = K; a0.pad_top = a0.pad_bottom = a0.pad_left = a0.pad_right = 1; a0.silu = true;
    Conv2dAttrs a0d = a0;
    a0d.silu_direct_offset = true;
    Conv2dAttrs a1;
    a1.kernel = 1; a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w0, b0, t_d, a0d);
    pd.conv2d(t_d, w1, b1_adj, out_d, a1d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w0, b0, t_r, a0);
    pr.conv2d(t_r, w1, b1, out_r, a1);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.2f) {
            if (mismatches < 8)
                std::printf("direct-offset cv3.2 pair mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset 3x3 256->256 -> 1x1 256->80 SiLU chain: %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_add_chain_case(Device& device) {
    constexpr unsigned C = 16, N = 16, H = 8, W = 8;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w1_elems = static_cast<std::size_t>(N) * C;
    const std::size_t w2_elems = static_cast<std::size_t>(N) * N * 3 * 3;
    std::vector<float> in(in_elems), w1(w1_elems), w2(w2_elems), b1(N), b2(N);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 133u);
    for (unsigned i = 0; i < N; ++i) {
        b1[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
        b2[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    }
    std::vector<float> b2_adj(N);
    for (unsigned o = 0; o < N; ++o) {
        double sum = 0.0;
        for (unsigned z = 0; z < N * 3 * 3; ++z) sum += w2[o * N * 9 + z];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(sum);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor mid_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor add_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor mid_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor add_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(H), static_cast<int>(W)}));
    Conv2dAttrs a1;
    a1.kernel = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    Conv2dAttrs a2;
    a2.kernel = 3;
    a2.pad_top = a2.pad_bottom = a2.pad_left = a2.pad_right = 1;
    a2.silu = true;
    Conv2dAttrs a2d = a2;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w1, b1, mid_d, a1d);
    pd.binary(rknpu::BinaryOp::Add, mid_d, input, add_d);
    pd.conv2d(add_d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w1, b1, mid_r, a1);
    pr.binary(rknpu::BinaryOp::Add, mid_r, input, add_r);
    pr.conv2d(add_r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.05f) {
            if (mismatches < 8)
                std::printf("direct-offset add chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset Add chain (direct+normal -> padded SiLU conv): %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_direct_offset_pool_concat_chain_case(Device& device) {
    constexpr unsigned C = 16, H = 8, W = 8;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w1_elems = static_cast<std::size_t>(C) * C;
    const std::size_t w2_elems = static_cast<std::size_t>(C) * C * 2;
    std::vector<float> in(in_elems), w1(w1_elems), w2(w2_elems), b1(C), b2(C);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w1_elems; ++i) w1[i] = sample_w(i);
    for (std::size_t i = 0; i < w2_elems; ++i) w2[i] = sample_w(i + 211u);
    for (unsigned i = 0; i < C; ++i) {
        b1[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
        b2[i] = quant(0.015f * static_cast<float>(i % 3u) - 0.02f);
    }
    std::vector<float> b2_adj(C);
    for (unsigned o = 0; o < C; ++o) {
        double sum = 0.0;
        for (unsigned z = 0; z < C * 2; ++z) sum += w2[o * C * 2 + z];
        b2_adj[o] = b2[o] - rknpu::kSiluDirectOutputOffset * static_cast<float>(sum);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor mid_d = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor pool_d = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor cat_d = device.create_feature_tensor(
        Shape({static_cast<int>(C * 2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_d = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor mid_r = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor pool_r = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor cat_r = device.create_feature_tensor(
        Shape({static_cast<int>(C * 2), static_cast<int>(H), static_cast<int>(W)}));
    Tensor out_r = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    rknpu::MaxPool2dAttrs pool;
    pool.kernel_h = pool.kernel_w = 3;
    pool.stride_h = pool.stride_w = 1;
    pool.pad_top = pool.pad_bottom = pool.pad_left = pool.pad_right = 1;
    Conv2dAttrs a1;
    a1.kernel = 1;
    a1.silu = true;
    Conv2dAttrs a1d = a1;
    a1d.silu_direct_offset = true;
    Conv2dAttrs a2;
    a2.kernel = 1;
    a2.silu = true;
    Conv2dAttrs a2d = a2;
    a2d.input_offset = rknpu::kSiluDirectOutputOffset;
    Program pd(device);
    pd.conv2d(input, w1, b1, mid_d, a1d);
    pd.max_pool2d(mid_d, pool_d, pool);
    pd.concat({&mid_d, &pool_d}, cat_d);
    pd.conv2d(cat_d, w2, b2_adj, out_d, a2d);
    pd.submit();
    Program pr(device);
    pr.conv2d(input, w1, b1, mid_r, a1);
    pr.max_pool2d(mid_r, pool_r, pool);
    pr.concat({&mid_r, &pool_r}, cat_r);
    pr.conv2d(cat_r, w2, b2, out_r, a2);
    pr.submit();
    const std::vector<float> gd = device.read_feature(out_d);
    const std::vector<float> gr = device.read_feature(out_r);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < gd.size(); ++i) {
        const float diff = std::fabs(gd[i] - gr[i]);
        if (diff > max_diff) max_diff = diff;
        if (diff > 0.05f) {
            if (mismatches < 8)
                std::printf("direct-offset pool/concat chain mismatch %zu: got %g ref %g\n",
                            i, gd[i], gr[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv direct-offset MaxPool+Concat chain: %d/%zu mismatches, max diff %g\n",
                mismatches, gd.size(), max_diff);
    return mismatches == 0;
}

bool run_conv2d_add_case(Device& device, const char* name, unsigned C,
                         unsigned N, unsigned H, unsigned W, unsigned K,
                         unsigned stride, unsigned pad, bool silu) {
    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    const std::size_t in_elems = static_cast<std::size_t>(C) * H * W;
    const std::size_t w_elems = static_cast<std::size_t>(N) * C * K * K;
    const std::size_t out_elems = static_cast<std::size_t>(N) * Hout * Wout;
    std::vector<float> in(in_elems), wt(w_elems), bias(N), residual(out_elems);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) wt[i] = sample_w(i + 17u);
    for (std::size_t i = 0; i < out_elems; ++i)
        residual[i] = quant(0.25f * std::sin(static_cast<float>(i) * 0.37f));
    for (unsigned i = 0; i < N; ++i)
        bias[i] = quant(0.02f * static_cast<float>(i % 5u) - 0.04f);
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    device.write_feature(input, in);
    Tensor res = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    device.write_feature(res, residual);
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor mid = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor expect = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = silu;
    {
        Program ref(device);
        ref.conv2d(input, wt, bias, mid, attrs);
        ref.binary(rknpu::BinaryOp::Add, mid, res, expect);
        ref.submit();
    }
    {
        Program fused(device);
        fused.conv2d_add(input, wt, bias, res, out, attrs);
        fused.submit();
    }
    const std::vector<float> got = device.read_feature(out);
    const std::vector<float> want = device.read_feature(expect);
    double max_diff = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - want[i]);
        if (diff > max_diff) max_diff = diff;
        const float tol = 2.0e-3f + 1.0e-3f * std::fabs(want[i]);
        if (diff > tol) {
            if (mismatches < 8)
                std::printf("conv2d_add %s mismatch %zu: got %g expected %g\n",
                            name, i, got[i], want[i]);
            ++mismatches;
        }
    }
    std::printf("RK3588 conv2d_add %s: %d/%zu mismatches, max diff %g\n",
                name, mismatches, got.size(), max_diff);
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
        ok = run_case(device, "dw24", 20, 20, 24, 24, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "dw24_nosilu", 20, 20, 24, 24, 3, 1, 1, true, false, false) && ok;
        ok = run_case(device, "raw_dw24", 20, 20, 24, 24, 3, 1, 1, true, true, false, true) && ok;
        ok = run_case(device, "dw56", 20, 20, 56, 56, 3, 1, 1, true, true, false) && ok;
        ok = run_case(device, "dw56_k5", 20, 20, 56, 56, 5, 1, 2, true, false, false) && ok;
        ok = run_case(device, "dw88", 20, 20, 88, 88, 3, 1, 1, true, false, false) && ok;
        ok = run_case(device, "dw120", 20, 20, 120, 120, 3, 1, 1, true, true, false) && ok;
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
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_silu") == 0)
            ok = run_direct_offset_bias_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_wide") == 0)
            ok = run_direct_offset_wide_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_q6") == 0)
            ok = run_direct_offset_q6_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_mid") == 0)
            ok = run_direct_offset_mid_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_chain") == 0)
            ok = run_direct_offset_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_chain3") == 0)
            ok = run_direct_offset_chain3_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_chain_mixed") == 0)
            ok = run_direct_offset_chain_mixed_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_cv3") == 0)
            ok = run_direct_offset_cv3_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_dwchain") == 0)
            ok = run_direct_offset_depthwise_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_dwdirect") == 0)
            ok = run_direct_offset_depthwise_direct_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_cv32pair") == 0)
            ok = run_direct_offset_cv32_pair_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_add_chain") == 0)
            ok = run_direct_offset_add_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "raw_direct_offset_pool_concat") == 0)
            ok = run_direct_offset_pool_concat_chain_case(device) && ok;
        if (g_filter == nullptr || std::strcmp(g_filter, "conv2d_add") == 0) {
            ok = run_conv2d_add_case(device, "serial silu", 32, 32, 8, 8, 3, 1, 1, true) && ok;
            ok = run_conv2d_add_case(device, "serial no-silu", 32, 32, 8, 8, 3, 1, 1, false) && ok;
            ok = run_conv2d_add_case(device, "c8 silu", 8, 16, 8, 8, 3, 1, 1, true) && ok;
            ok = run_conv2d_add_case(device, "parallel silu", 64, 64, 40, 40, 3, 1, 1, true) && ok;
            ok = run_conv2d_add_case(device, "parallel no-silu", 64, 64, 40, 40, 3, 1, 1, false) && ok;
            ok = run_conv2d_add_case(device, "tiled silu", 32, 128, 20, 20, 3, 1, 1, true) && ok;
            ok = run_conv2d_add_case(device, "wide banded silu", 32, 64, 100, 64, 3, 1, 1, true) && ok;
            ok = run_conv2d_add_case(device, "wide banded no-silu", 32, 64, 100, 64, 3, 1, 1, false) && ok;
            ok = run_conv2d_add_case(device, "wide banded tiled silu", 32, 128, 160, 40, 3, 1, 1, true) && ok;
        }
        ok = run_case(device, "raw_direct_offset_conv", 20, 20, 16, 32, 3, 1, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_offset_c256", 20, 20, 256, 256, 3, 1, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_offset_dw", 20, 20, 16, 16, 3, 1, 1, true, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_offset_dw24", 20, 20, 24, 24, 3, 1, 1, true, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_c64n64h80", 80, 80, 64, 64, 3, 1, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_c128n128h40", 40, 40, 128, 128, 3, 1, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_s2", 80, 80, 64, 64, 3, 2, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_c80", 20, 20, 80, 80, 3, 1, 1, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_c256k1", 20, 20, 256, 128, 1, 1, 0, false, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_dw64", 20, 20, 64, 64, 3, 1, 1, true, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_direct_dw256", 20, 20, 256, 256, 3, 1, 1, true, true, false, true, 0, true) && ok;
        ok = run_case(device, "raw_dw256_nosilu", 20, 20, 256, 256, 3, 1, 1, true, false, false, true) && ok;
        ok = run_case(device, "raw_dw64_nosilu", 20, 20, 64, 64, 3, 1, 1, true, false, false, true) && ok;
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
        ok = run_case(device, "batch_silu", 320, 320, 16, 32, 3, 2, 1, false, true, false, false, 0) && ok;
        ok = run_case(device, "c3_direct_s2", 20, 16, 3, 16, 3, 2, 1, false, true, true, false, 0, true) && ok;
        ok = run_case(device, "c3_direct_banded", 64, 64, 3, 16, 3, 1, 1, false, true, true, false, 0, true) && ok;
        ok = run_case(device, "c3_direct_mid", 64, 64, 3, 16, 3, 1, 1, false, true, true, false, 0, true, true) && ok;
        if (!ok) return 1;
        std::printf("RK3588 conv tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 conv test failed: %s\n", error.what());
        return 1;
    }
}
