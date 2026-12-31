#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "program_internal.hpp"
#include "soc_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <vector>

namespace {

using rknpu::Buffer;
using rknpu::Conv2dAttrs;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::MaxPool2dAttrs;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

constexpr int kC = 64;
constexpr int kN = 64;
constexpr int kH = 64;
constexpr int kW = 64;

Tensor make_feature(Device& device, int c, int h, int w) {
    return device.create_feature_tensor(Shape({c, h, w}));
}

std::vector<float> sample_input() {
    std::vector<float> x((size_t)kC * kH * kW);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (float)((int)(i * 37u + 11u) % 101 - 50) / 64.f;
    return x;
}

std::vector<float> sample_weights() {
    std::vector<float> w((size_t)kN * kC * 9);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = (float)((int)(i * 53u + 7u) % 37 - 18) / 128.f;
    return w;
}

std::vector<float> sample_bias() {
    std::vector<float> b(kN);
    for (int i = 0; i < kN; ++i) b[(size_t)i] = 0.03125f * (float)(i % 7 - 3);
    return b;
}

Buffer make_bias(Device& device, const std::vector<float>& bias) {
    Buffer b = device.allocate(bias.size() * sizeof(float));
    b.write(bias.data(), bias.size() * sizeof(float));
    return b;
}

std::vector<float> read_output(Device& device, const Tensor& out) {
    return device.read_feature(out);
}

bool run_conv_case(Device& device) {
    const std::vector<float> x = sample_input();
    const std::vector<float> w = sample_weights();
    const std::vector<float> b = sample_bias();
    const auto packed_w = device.pack_conv_weight_fp16(w, kN, kC, 3);
    Buffer wb = device.allocate(packed_w.size() * sizeof(std::uint16_t));
    wb.write(packed_w.data(), packed_w.size() * sizeof(std::uint16_t));
    Buffer bb = make_bias(device, b);

    Tensor in = make_feature(device, kC, kH, kW);
    Tensor out_serial = make_feature(device, kN, kH, kW);
    Tensor out_parallel = make_feature(device, kN, kH, kW);
    device.write_feature(in, x);

    Conv2dAttrs attrs;
    attrs.kernel = 3;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = 1;
    attrs.silu = true;

    Program serial(device);
    serial.set_core_limit(1);
    serial.conv2d(in, wb, bb, out_serial, attrs);
    serial.submit();

    Program parallel(device);
    parallel.conv2d(in, wb, bb, out_parallel, attrs);
    parallel.submit();

    const std::vector<float> a = read_output(device, out_serial);
    const std::vector<float> c = read_output(device, out_parallel);
    if (a.size() != c.size()) {
        std::fprintf(stderr, "conv-parallel: output size mismatch\n");
        return false;
    }
    float max_diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(a[i] - c[i]));
    std::printf("RK3588 conv parallel (multi-band SiLU): max 1-core vs 3-core diff %g\n",
                max_diff);
    return max_diff == 0.f;
}

bool run_ppu_boundary_case(Device& device) {
    const std::vector<float> x = sample_input();
    const std::vector<float> w = sample_weights();
    const std::vector<float> b = sample_bias();
    const auto packed_w = device.pack_conv_weight_fp16(w, kN, kC, 3);
    Buffer wb = device.allocate(packed_w.size() * sizeof(std::uint16_t));
    wb.write(packed_w.data(), packed_w.size() * sizeof(std::uint16_t));
    Buffer bb = make_bias(device, b);

    Tensor in = make_feature(device, kC, kH, kW);
    Tensor pooled = make_feature(device, kC, kH, kW);
    Tensor out_fused = make_feature(device, kN, kH, kW);
    Tensor out_pooled = make_feature(device, kN, kH, kW);
    device.write_feature(in, x);

    MaxPool2dAttrs pool;
    pool.kernel_h = pool.kernel_w = 3;
    pool.stride_h = pool.stride_w = 1;
    pool.pad_top = pool.pad_bottom = pool.pad_left = pool.pad_right = 1;
    Conv2dAttrs attrs;
    attrs.kernel = 3;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = 1;
    attrs.silu = true;

    // One Program: PPU MaxPool immediately followed by a multi-band Conv.
    // The parallel-group guard keeps the Conv serial unless the encoder can
    // insert a cheap non-PPU bridge task; either way the output must match
    // the same operators in separate Programs.
    Program chained(device);
    chained.max_pool2d(in, pooled, pool);
    chained.conv2d(pooled, wb, bb, out_fused, attrs);
    chained.submit();

    // Reference: MaxPool and Conv in separate Programs.
    Program p_pool(device);
    p_pool.max_pool2d(in, pooled, pool);
    p_pool.submit();
    Program p_conv(device);
    p_conv.conv2d(pooled, wb, bb, out_pooled, attrs);
    p_conv.submit();

    const std::vector<float> a = read_output(device, out_fused);
    const std::vector<float> c = read_output(device, out_pooled);
    if (a.size() != c.size()) {
        std::fprintf(stderr, "conv-parallel: PPU chain size mismatch\n");
        return false;
    }
    float max_diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(a[i] - c[i]));
    std::printf("RK3588 PPU->conv guard: max diff %g\n", max_diff);
    return max_diff == 0.f;
}

bool run_ppu_boundary_b2_bridge_case(Device& device) {
    constexpr int C = 512, N = 256, H = 20, W = 20;
    std::vector<float> x((size_t)C * H * W);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (float)((int)(i * 37u + 11u) % 101 - 50) / 64.f;
    std::vector<float> w((size_t)N * C);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = (float)((int)(i * 53u + 7u) % 37 - 18) / 128.f;
    std::vector<float> b(N);
    for (int i = 0; i < N; ++i) b[(size_t)i] = 0.03125f * (float)(i % 7 - 3);
    const auto packed_w = device.pack_conv_weight_fp16(w, N, C, 1);
    Buffer wb = device.allocate(packed_w.size() * 2u);
    wb.write(packed_w.data(), packed_w.size() * 2u);
    Buffer bb = device.allocate(b.size() * 4u);
    bb.write(b.data(), b.size() * 4u);
    Tensor in = device.create_feature_tensor(Shape({C, H, W}));
    Tensor pooled = device.create_feature_tensor(Shape({C, H, W}));
    Tensor out_chained = device.create_feature_tensor(Shape({N, H, W}));
    Tensor out_separate = device.create_feature_tensor(Shape({N, H, W}));
    device.write_feature(in, x);

    MaxPool2dAttrs pool;
    pool.kernel_h = pool.kernel_w = 3;
    pool.stride_h = pool.stride_w = 1;
    pool.pad_top = pool.pad_bottom = pool.pad_left = pool.pad_right = 1;
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;
    attrs.silu = true;

    Program chained(device);
    chained.max_pool2d(in, pooled, pool);
    chained.conv2d(pooled, wb, bb, out_chained, attrs);
    chained.submit();

    Program p_pool(device);
    p_pool.max_pool2d(in, pooled, pool);
    p_pool.submit();
    Program p_conv(device);
    p_conv.conv2d(pooled, wb, bb, out_separate, attrs);
    p_conv.submit();

    const std::vector<float> a = read_output(device, out_chained);
    const std::vector<float> c = read_output(device, out_separate);
    if (a.size() != c.size()) {
        std::fprintf(stderr, "conv-parallel: PPU B2 bridge size mismatch\n");
        return false;
    }
    float max_diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(a[i] - c[i]));
    std::printf("RK3588 PPU->conv B2 bridge: max diff %g\n", max_diff);
    return max_diff == 0.f;
}

bool run_batch_lanes_test(Device& device) {
    constexpr int C = 64, N = 64, H = 32, W = 32;
    std::vector<float> xa((size_t)C * H * W), xb((size_t)C * H * W);
    std::vector<float> wa((size_t)N * C * 9), wb((size_t)N * C * 9);
    for (size_t i = 0; i < xa.size(); ++i) {
        xa[i] = (float)((int)(i * 13u + 5u) % 41 - 20) / 32.f;
        xb[i] = (float)((int)(i * 29u + 3u) % 43 - 21) / 32.f;
    }
    for (size_t i = 0; i < wa.size(); ++i) {
        wa[i] = (float)((int)(i * 7u + 1u) % 23 - 11) / 128.f;
        wb[i] = (float)((int)(i * 17u + 9u) % 19 - 9) / 128.f;
    }
    std::vector<float> ba(N), bb(N);
    for (int i = 0; i < N; ++i) {
        ba[(size_t)i] = 0.015625f * (float)(i % 5 - 2);
        bb[(size_t)i] = 0.015625f * (float)(i % 7 - 3);
    }
    auto packed_a = device.pack_conv_weight_fp16(wa, N, C, 3);
    auto packed_b = device.pack_conv_weight_fp16(wb, N, C, 3);
    Buffer wba = device.allocate(packed_a.size() * 2u);
    Buffer wbb = device.allocate(packed_b.size() * 2u);
    wba.write(packed_a.data(), packed_a.size() * 2u);
    wbb.write(packed_b.data(), packed_b.size() * 2u);
    Buffer bba = make_bias(device, ba);
    Buffer bbb = make_bias(device, bb);

    Tensor ina = make_feature(device, C, H, W);
    Tensor inb = make_feature(device, C, H, W);
    Tensor outa_ref = make_feature(device, N, H, W);
    Tensor outb_ref = make_feature(device, N, H, W);
    Tensor outa = make_feature(device, N, H, W);
    Tensor outb = make_feature(device, N, H, W);
    device.write_feature(ina, xa);
    device.write_feature(inb, xb);

    Conv2dAttrs attrs;
    attrs.kernel = 3;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = 1;
    attrs.silu = true;

    Program ref_a(device);
    ref_a.conv2d(ina, wba, bba, outa_ref, attrs);
    ref_a.submit();
    Program ref_b(device);
    ref_b.conv2d(inb, wbb, bbb, outb_ref, attrs);
    ref_b.submit();

    Program batch(device);
    batch.begin_parallel_batch();
    batch.begin_batch_lane();
    batch.conv2d(ina, wba, bba, outa, attrs);
    batch.end_batch_lane();
    batch.begin_batch_lane();
    batch.conv2d(inb, wbb, bbb, outb, attrs);
    batch.end_batch_lane();
    batch.end_parallel_batch();
    if (rknpu::detail::ProgramAccess::state(batch).batches.size() != 1u) {
        std::fprintf(stderr, "batch_lanes: batch was not recorded\n");
        return false;
    }
    batch.submit();

    const std::vector<float> a = read_output(device, outa);
    const std::vector<float> b = read_output(device, outb);
    const std::vector<float> ar = read_output(device, outa_ref);
    const std::vector<float> br = read_output(device, outb_ref);
    if (a.size() != ar.size() || b.size() != br.size()) {
        std::fprintf(stderr, "batch_lanes: output size mismatch\n");
        return false;
    }
    float diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - ar[i]));
        diff = std::max(diff, std::fabs(b[i] - br[i]));
    }
    std::printf("RK3588 parallel batch lanes (two conv lanes): max diff %g\n", diff);
    return diff == 0.f;
}

bool run_batch_partial_test(Device& device) {
    // Lanes with unequal slice counts merge their common slices and run the
    // remaining slices afterwards.  Lane 0 is one parallel convolution; lane 1
    // is a convolution followed by an elementwise Add (two slices).  Both use
    // SiLU so per-core LUT reloads and chain redistribution are exercised.
    constexpr int C = 128, N = 128, H = 40, W = 40;
    std::vector<float> x((size_t)C * H * W), extra((size_t)N * H * W);
    std::vector<float> w((size_t)N * C);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (float)((int)(i * 13u + 5u) % 41 - 20) / 32.f;
    for (size_t i = 0; i < extra.size(); ++i)
        extra[i] = (float)((int)(i * 29u + 3u) % 43 - 21) / 32.f;
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = (float)((int)(i * 7u + 1u) % 23 - 11) / 128.f;
    std::vector<float> bias(N, 0.f);
    auto packed = device.pack_conv_weight_fp16(w, N, C, 1);
    Buffer wbuf = device.allocate(packed.size() * 2u);
    wbuf.write(packed.data(), packed.size() * 2u);
    Buffer bbuf = make_bias(device, bias);
    Tensor in = make_feature(device, C, H, W);
    Tensor ex = make_feature(device, N, H, W);
    device.write_feature(in, x);
    device.write_feature(ex, extra);
    Tensor out0 = make_feature(device, N, H, W);
    Tensor out1 = make_feature(device, N, H, W);
    Tensor tmp = make_feature(device, N, H, W);
    Tensor out0_ref = make_feature(device, N, H, W);
    Tensor out1_ref = make_feature(device, N, H, W);
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;
    attrs.silu = true;

    Program ref(device);
    ref.conv2d(in, wbuf, bbuf, out0_ref, attrs);
    ref.conv2d(in, wbuf, bbuf, tmp, attrs);
    ref.binary(rknpu::BinaryOp::Add, tmp, ex, out1_ref);
    ref.submit();

    Program batch(device);
    batch.begin_parallel_batch();
    batch.begin_batch_lane();
    batch.conv2d(in, wbuf, bbuf, out0, attrs);
    batch.end_batch_lane();
    batch.begin_batch_lane();
    batch.conv2d(in, wbuf, bbuf, tmp, attrs);
    batch.binary(rknpu::BinaryOp::Add, tmp, ex, out1);
    batch.end_batch_lane();
    batch.end_parallel_batch();
    batch.submit();

    const std::vector<float> a = read_output(device, out0);
    const std::vector<float> b = read_output(device, out1);
    const std::vector<float> ar = read_output(device, out0_ref);
    const std::vector<float> br = read_output(device, out1_ref);
    float diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - ar[i]));
        diff = std::max(diff, std::fabs(b[i] - br[i]));
    }
    std::printf("RK3588 parallel batch partial lanes (unequal slices): max diff %g\n",
                diff);
    return diff == 0.f;
}

bool run_batch_fallback_test(Device& device) {
    // Lanes with different slice counts merge their common slices and run
    // the remaining slices afterwards.
    constexpr int C = 32, N = 32, H = 16, W = 16;
    std::vector<float> x((size_t)C * H * W);
    std::vector<float> w((size_t)N * C);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = (float)((int)(i * 11u + 3u) % 31 - 15) / 16.f;
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = (float)((int)(i * 5u + 1u) % 17 - 8) / 64.f;
    std::vector<float> bias(N, 0.f);
    auto packed = device.pack_conv_weight_fp16(w, N, C, 1);
    Buffer wbuf = device.allocate(packed.size() * 2u);
    wbuf.write(packed.data(), packed.size() * 2u);
    Buffer bbuf = make_bias(device, bias);
    Tensor in = make_feature(device, C, H, W);
    device.write_feature(in, x);
    Tensor out_conv = make_feature(device, N, H, W);
    Tensor out_sum = make_feature(device, N, H, W);
    Tensor out_conv_ref = make_feature(device, N, H, W);
    Tensor out_sum_ref = make_feature(device, N, H, W);
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;

    Program ref_conv(device);
    ref_conv.conv2d(in, wbuf, bbuf, out_conv_ref, attrs);
    ref_conv.submit();
    Program ref_sum(device);
    ref_sum.conv2d(in, wbuf, bbuf, out_sum_ref, attrs);
    ref_sum.binary(rknpu::BinaryOp::Add, out_sum_ref, out_sum_ref, out_sum_ref);
    ref_sum.submit();

    Program batch(device);
    batch.begin_parallel_batch();
    batch.begin_batch_lane();
    batch.conv2d(in, wbuf, bbuf, out_conv, attrs);
    batch.end_batch_lane();
    batch.begin_batch_lane();
    batch.conv2d(in, wbuf, bbuf, out_sum, attrs);
    batch.binary(rknpu::BinaryOp::Add, out_sum, out_sum, out_sum);
    batch.end_batch_lane();
    batch.end_parallel_batch();
    batch.submit();

    const std::vector<float> a = read_output(device, out_conv);
    const std::vector<float> b = read_output(device, out_sum);
    const std::vector<float> ar = read_output(device, out_conv_ref);
    const std::vector<float> br = read_output(device, out_sum_ref);
    float diff = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::fabs(a[i] - ar[i]));
        diff = std::max(diff, std::fabs(b[i] - br[i]));
    }
    std::printf("RK3588 parallel batch mismatched lanes: max diff %g\n",
                diff);
    return diff == 0.f;
}

bool run_batch_api_errors_test(Device& device) {
    Program program(device);
    bool ok = true;
    auto expect = [&](rknpu::ErrorCode code, const char* what,
                      const std::function<void()>& fn) {
        try {
            fn();
        } catch (const Error& error) {
            if (error.code() == code) return true;
            std::fprintf(stderr, "batch_api: %s: wrong error code\n", what);
            return false;
        }
        std::fprintf(stderr, "batch_api: %s: no error thrown\n", what);
        return false;
    };
    ok = expect(ErrorCode::InvalidState, "lane without batch",
                [&] { program.begin_batch_lane(); }) && ok;
    ok = expect(ErrorCode::InvalidState, "end lane without lane",
                [&] { program.end_batch_lane(); }) && ok;
    program.begin_parallel_batch();
    ok = expect(ErrorCode::InvalidState, "nested batch",
                [&] { program.begin_parallel_batch(); }) && ok;
    program.begin_batch_lane();
    ok = expect(ErrorCode::InvalidState, "nested lane",
                [&] { program.begin_batch_lane(); }) && ok;
    ok = expect(ErrorCode::InvalidState, "submit while lane open",
                [&] { program.submit(); }) && ok;
    ok = expect(ErrorCode::InvalidState, "end batch with open lane",
                [&] { program.end_parallel_batch(); }) && ok;
    program.end_batch_lane();
    program.end_parallel_batch();
    std::printf("RK3588 parallel batch API validation: %s\n",
                ok ? "ok" : "FAILED");
    return ok;
}

bool run_guard_unit_test(Device& device) {
    Program program(device);
    if (!rknpu::detail::ProgramAccess::can_begin_parallel(program)) {
        std::fprintf(stderr, "conv-parallel: empty program is not parallel-allowed\n");
        return false;
    }
    rknpu::detail::RawTask ppu;
    ppu.body.push_back(0u);
    ppu.reset_after_submit = true;
    rknpu::detail::ProgramAccess::append(program, std::move(ppu));
    if (rknpu::detail::ProgramAccess::can_begin_parallel(program)) {
        std::fprintf(stderr, "conv-parallel: PPU tail did not suppress parallel group\n");
        return false;
    }
    if (rknpu::detail::ProgramAccess::begin_parallel(program) != 0) {
        std::fprintf(stderr, "conv-parallel: begin_parallel after PPU was not suppressed\n");
        return false;
    }
    rknpu::detail::ProgramAccess::end_parallel(program);
    return true;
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
        if (const int skipped = test_support::skip_unless_rk3588(device); skipped != 0)
            return skipped;
        bool ok = run_guard_unit_test(device);
        ok = run_batch_lanes_test(device) && ok;
        ok = run_batch_fallback_test(device) && ok;
        ok = run_batch_partial_test(device) && ok;
        ok = run_batch_api_errors_test(device) && ok;
        ok = run_conv_case(device) && ok;
        ok = run_ppu_boundary_case(device) && ok;
        ok = run_ppu_boundary_b2_bridge_case(device) && ok;
        std::printf("RK3588 conv parallel tests: %s\n", ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const Error& error) {
        std::fprintf(stderr, "RK3588 conv parallel test failed: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 conv parallel test failed: %s\n", error.what());
        return 1;
    }
}
