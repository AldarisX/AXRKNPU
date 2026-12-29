#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <tuple>
#include <vector>

namespace {

float sample(unsigned index) {
    return 0.125f + static_cast<float>((index * 37u + 11u) % 64u) / 32.0f;
}

template <typename Fn>
bool expect_error(rknpu::ErrorCode code, Fn&& fn) {
    try {
        fn();
    } catch (const rknpu::Error& error) {
        return error.code() == code;
    }
    return false;
}

void report_diff(const std::vector<float>& got, const std::vector<float>& ref,
                 double* max_abs, double* max_rel) {
    double ma = 0.0, mr = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (d > ma) ma = d;
        if (std::fabs(ref[i]) > 1e-3) {
            const double r = d / std::fabs(static_cast<double>(ref[i]));
            if (r > mr) mr = r;
        }
    }
    *max_abs = ma;
    *max_rel = mr;
}

bool check_close(const std::vector<float>& got, const std::vector<float>& ref,
                 double abs_tol, double rel_tol, const char* what) {
    if (got.size() != ref.size()) {
        std::printf("%s: size mismatch\n", what);
        return false;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (!(d <= abs_tol + rel_tol * std::fabs(static_cast<double>(ref[i])))) {
            std::printf("%s: mismatch at %zu got=%g ref=%g\n", what, i, got[i],
                        ref[i]);
            return false;
        }
    }
    return true;
}

bool run_feature_case(rknpu::Device& device, const char* name, unsigned C,
                      unsigned N, unsigned H, unsigned W, unsigned K,
                      unsigned stride, unsigned pad, bool depthwise,
                      bool with_bias, double abs_tol, double rel_tol) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned Hout = (H + 2 * pad - K) / stride + 1;
    const unsigned Wout = (W + 2 * pad - K) / stride + 1;
    std::vector<float> input(static_cast<std::size_t>(C) * H * W);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 37u) % 101u) - 50) / 25.0f;
    const std::size_t weight_count =
        depthwise ? static_cast<std::size_t>(C) * K * K
                  : static_cast<std::size_t>(N) * C * K * K;
    std::vector<float> weight(weight_count);
    for (std::size_t i = 0; i < weight.size(); ++i)
        weight[i] = static_cast<float>(static_cast<int>((i * 13u) % 23u) - 11) / 64.0f;
    std::vector<float> bias(N);
    for (unsigned i = 0; i < N; ++i)
        bias[i] = static_cast<float>(static_cast<int>(i % 7u) - 3) / 16.0f;
    std::vector<float> scaled_weight = weight;
    std::vector<float> scaled_bias = bias;
    for (float& v : scaled_weight) v *= rknpu::kSiluScaledWeightScale;
    for (float& v : scaled_bias) v *= rknpu::kSiluScaledWeightScale;

    auto pack = [&](const std::vector<float>& ww, const std::vector<float>& bb) {
        std::vector<std::uint16_t> packed =
            depthwise ? device.pack_depthwise_weight_fp16(ww, C, K)
                      : device.pack_conv_weight_fp16(ww, N, C, K);
        Buffer wb = device.allocate(packed.size() * sizeof(std::uint16_t));
        wb.write(packed.data(), packed.size() * sizeof(std::uint16_t));
        Buffer bias_buf;
        if (with_bias) {
            bias_buf = device.allocate(bb.size() * sizeof(float));
            bias_buf.write(bb.data(), bb.size() * sizeof(float));
        }
        return std::make_pair(wb, bias_buf);
    };
    auto [wb_ref, bb_ref] = pack(weight, bias);
    auto [wb_got, bb_got] = pack(scaled_weight, scaled_bias);
    Tensor in = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor ref = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    Tensor got = device.create_feature_tensor(
        Shape({static_cast<int>(N), static_cast<int>(Hout), static_cast<int>(Wout)}));
    device.write_feature(in, input);
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = true;
    attrs.depthwise = depthwise;
    {
        Program p(device);
        if (with_bias) p.conv2d(in, wb_ref, bb_ref, ref, attrs);
        else p.conv2d(in, wb_ref, ref, attrs);
        p.submit();
    }
    attrs.silu_scaled = true;
    {
        Program p(device);
        if (with_bias) p.conv2d(in, wb_got, bb_got, got, attrs);
        else p.conv2d(in, wb_got, got, attrs);
        p.submit();
    }
    const std::vector<float> r = device.read_feature(ref);
    const std::vector<float> g = device.read_feature(got);
    double ma = 0.0, mr = 0.0;
    report_diff(g, r, &ma, &mr);
    std::printf("%-22s max_abs=%g max_rel=%g\n", name, ma, mr);
    return check_close(g, r, abs_tol, rel_tol, name);
}

bool run_high_range(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 16, N = 16, H = 16, W = 16;
    const unsigned pixels = H * W;
    std::vector<float> input(static_cast<std::size_t>(C) * pixels);
    for (unsigned c = 0; c < C; ++c)
        for (unsigned t = 0; t < pixels; ++t)
            input[static_cast<std::size_t>(c) * pixels + t] =
                -6.0f + static_cast<float>(t) * 156.0f / static_cast<float>(pixels - 1);
    std::vector<float> weight(static_cast<std::size_t>(N) * C, 0.0f);
    for (unsigned n = 0; n < N; ++n) weight[static_cast<std::size_t>(n) * C + n] = 1.0f;
    std::vector<float> bias(N, 0.0f);
    for (unsigned n = 0; n < N; ++n)
        bias[n] = 0.25f * (static_cast<float>(n % 5u) - 2.0f);
    std::vector<float> sw = weight, sb = bias;
    for (float& v : sw) v *= rknpu::kSiluScaledWeightScale;
    for (float& v : sb) v *= rknpu::kSiluScaledWeightScale;
    auto make_bufs = [&](const std::vector<float>& ww, const std::vector<float>& bb) {
        auto packed = device.pack_conv_weight_fp16(ww, N, C, 1);
        Buffer wb = device.allocate(packed.size() * sizeof(std::uint16_t));
        wb.write(packed.data(), packed.size() * sizeof(std::uint16_t));
        Buffer bias_buf = device.allocate(bb.size() * sizeof(float));
        bias_buf.write(bb.data(), bb.size() * sizeof(float));
        return std::make_pair(wb, bias_buf);
    };
    auto [wr, br] = make_bufs(weight, bias);
    auto [wg, bg] = make_bufs(sw, sb);
    Tensor in = device.create_feature_tensor(Shape({(int)C, (int)H, (int)W}));
    Tensor ref = device.create_feature_tensor(Shape({(int)N, (int)H, (int)W}));
    Tensor got = device.create_feature_tensor(Shape({(int)N, (int)H, (int)W}));
    device.write_feature(in, input);
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = 0;
    attrs.silu = true;
    { Program p(device); p.conv2d(in, wr, br, ref, attrs); p.submit(); }
    attrs.silu_scaled = true;
    { Program p(device); p.conv2d(in, wg, bg, got, attrs); p.submit(); }
    const std::vector<float> r = device.read_feature(ref);
    const std::vector<float> g = device.read_feature(got);
    double ma = 0.0, mr = 0.0;
    report_diff(g, r, &ma, &mr);
    std::printf("%-22s max_abs=%g max_rel=%g\n", "scaled SiLU high range", ma, mr);
    return check_close(g, r, 0.5, 0.02, "scaled SiLU high range");
}

bool run_compact_case(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 3, N = 16, H = 8, W = 8, K = 3, pad = 1;
    const unsigned Hout = H + 2 * pad - K + 1;
    const unsigned Wout = W + 2 * pad - K + 1;
    std::vector<float> input(static_cast<std::size_t>(C) * H * W);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 19u) % 41u) - 20) / 16.0f;
    std::vector<float> weight(static_cast<std::size_t>(N) * C * K * K);
    for (std::size_t i = 0; i < weight.size(); ++i)
        weight[i] = static_cast<float>(static_cast<int>((i * 7u) % 17u) - 8) / 64.0f;
    std::vector<float> bias(N);
    for (unsigned i = 0; i < N; ++i)
        bias[i] = static_cast<float>(static_cast<int>(i % 5u) - 2) / 16.0f;
    std::vector<float> sw = weight, sb = bias;
    for (float& v : sw) v *= rknpu::kSiluScaledWeightScale;
    for (float& v : sb) v *= rknpu::kSiluScaledWeightScale;
    const std::vector<std::uint16_t> packed_input =
        device.pack_compact_c3_nchw_fp16(input, H, W);
    Buffer in_buf = device.allocate(packed_input.size() * sizeof(std::uint16_t));
    in_buf.write(packed_input.data(), packed_input.size() * sizeof(std::uint16_t));
    auto pack_w = [&](const std::vector<float>& ww) {
        auto packed = device.pack_conv_weight_c3_fp16(ww, N, K);
        Buffer b = device.allocate(packed.size() * sizeof(std::uint16_t));
        b.write(packed.data(), packed.size() * sizeof(std::uint16_t));
        return b;
    };
    Buffer wr = pack_w(weight), wg = pack_w(sw);
    Buffer br = device.allocate(bias.size() * sizeof(float));
    br.write(bias.data(), bias.size() * sizeof(float));
    Buffer bg = device.allocate(sb.size() * sizeof(float));
    bg.write(sb.data(), sb.size() * sizeof(float));
    Tensor ref = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    Tensor got = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    Conv2dAttrs attrs;
    attrs.kernel = K;
    attrs.stride = 1;
    attrs.pad_top = attrs.pad_bottom = attrs.pad_left = attrs.pad_right = pad;
    attrs.silu = true;
    { Program p(device); p.conv2d_compact_c3(in_buf, H, W, wr, br, ref, attrs); p.submit(); }
    attrs.silu_scaled = true;
    { Program p(device); p.conv2d_compact_c3(in_buf, H, W, wg, bg, got, attrs); p.submit(); }
    const std::vector<float> r = device.read_feature(ref);
    const std::vector<float> g = device.read_feature(got);
    double ma = 0.0, mr = 0.0;
    report_diff(g, r, &ma, &mr);
    std::printf("%-22s max_abs=%g max_rel=%g\n", "scaled SiLU compact C3", ma, mr);
    return check_close(g, r, 0.05, 0.02, "scaled SiLU compact C3");
}

bool run_keep_case(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 16, N = 16, H = 8, W = 8, K = 3, pad = 1;
    const unsigned Hout = H + 2 * pad - K + 1;
    const unsigned Wout = W + 2 * pad - K + 1;
    std::vector<float> input(static_cast<std::size_t>(C) * H * W);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 37u) % 101u) - 50) / 25.0f;
    std::vector<float> pw(static_cast<std::size_t>(N) * C * K * K);
    for (std::size_t i = 0; i < pw.size(); ++i)
        pw[i] = static_cast<float>(static_cast<int>((i * 13u) % 23u) - 11) / 64.0f;
    std::vector<float> pb(N);
    for (unsigned i = 0; i < N; ++i)
        pb[i] = static_cast<float>(static_cast<int>(i % 7u) - 3) / 16.0f;
    std::vector<float> cw(static_cast<std::size_t>(N) * N);
    for (std::size_t i = 0; i < cw.size(); ++i)
        cw[i] = static_cast<float>(static_cast<int>((i * 11u) % 31u) - 15) / 128.0f;
    std::vector<float> cb(N);
    for (unsigned i = 0; i < N; ++i)
        cb[i] = static_cast<float>(static_cast<int>(i % 5u) - 2) / 32.0f;
    std::vector<float> spw = pw, spb = pb, scw = cw;
    for (float& v : spw) v *= rknpu::kSiluScaledWeightScale;
    for (float& v : spb) v *= rknpu::kSiluScaledWeightScale;
    for (float& v : scw) v *= rknpu::kSiluScaledRestore;
    auto pack = [&](const std::vector<float>& ww, unsigned n, unsigned c,
                    unsigned k, const std::vector<float>& bb) {
        std::vector<std::uint16_t> packed = device.pack_conv_weight_fp16(ww, n, c, k);
        Buffer wb = device.allocate(packed.size() * sizeof(std::uint16_t));
        wb.write(packed.data(), packed.size() * sizeof(std::uint16_t));
        Buffer bias = device.allocate(bb.size() * sizeof(float));
        bias.write(bb.data(), bb.size() * sizeof(float));
        return std::make_pair(wb, bias);
    };
    auto [wp_ref, bp_ref] = pack(pw, N, C, K, pb);
    auto [wp_got, bp_got] = pack(spw, N, C, K, spb);
    auto [wc_ref, bc_ref] = pack(cw, N, N, 1, cb);
    auto [wc_got, bc_got] = pack(scw, N, N, 1, cb);
    Tensor in = device.create_feature_tensor(Shape({(int)C, (int)H, (int)W}));
    Tensor mid_ref = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    Tensor mid_got = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    Tensor ref = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    Tensor got = device.create_feature_tensor(Shape({(int)N, (int)Hout, (int)Wout}));
    device.write_feature(in, input);
    Conv2dAttrs prod;
    prod.kernel = K;
    prod.stride = 1;
    prod.pad_top = prod.pad_bottom = prod.pad_left = prod.pad_right = pad;
    prod.silu = true;
    Conv2dAttrs keep = prod;
    keep.silu_scaled = true;
    keep.silu_scaled_keep = true;
    Conv2dAttrs cons;
    cons.kernel = 1;
    cons.stride = 1;
    {
        Program p(device);
        p.conv2d(in, wp_ref, bp_ref, mid_ref, prod);
        p.conv2d(mid_ref, wc_ref, bc_ref, ref, cons);
        p.submit();
    }
    {
        Program p(device);
        p.conv2d(in, wp_got, bp_got, mid_got, keep);
        p.conv2d(mid_got, wc_got, bc_got, got, cons);
        p.submit();
    }
    const std::vector<float> r = device.read_feature(ref);
    const std::vector<float> g = device.read_feature(got);
    double ma = 0.0, mr = 0.0;
    report_diff(g, r, &ma, &mr);
    std::printf("%-22s max_abs=%g max_rel=%g\n", "scaled SiLU keep chain", ma, mr);
    return check_close(g, r, 0.05, 0.02, "scaled SiLU keep chain");
}

bool run_rejections(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 16, N = 8, H = 8, W = 8;
    Tensor in = device.create_feature_tensor(Shape({(int)C, (int)H, (int)W}));
    Tensor out = device.create_feature_tensor(Shape({(int)N, (int)H, (int)W}));
    Tensor res = device.create_feature_tensor(Shape({(int)N, (int)H, (int)W}));
    auto packed = device.pack_conv_weight_fp16(std::vector<float>((size_t)N * C, 0.0f), N, C, 1);
    Buffer wb = device.allocate(packed.size() * 2);
    wb.write(packed.data(), packed.size() * 2);
    Buffer bb = device.allocate(N * 4);
    std::vector<float> bias(N, 0.0f); bb.write(bias.data(), bias.size() * 4);
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;
    attrs.silu = true;
    attrs.silu_scaled = true;
    bool ok = true;
    // silu_scaled requires silu.
    {
        Conv2dAttrs a = attrs;
        a.silu = false;
        if (!expect_error(ErrorCode::InvalidArgument, [&] {
                Program p(device); p.conv2d(in, wb, bb, out, a);
            })) {
            std::printf("silu_scaled without silu was not rejected\n");
            ok = false;
        }
    }
    // Output C must be a multiple of 16 for the broadcast Mul scale-back.
    if (!expect_error(ErrorCode::Unsupported, [&] {
            Program p(device); p.conv2d(in, wb, bb, out, attrs);
        })) {
        std::printf("silu_scaled with N=8 was not rejected\n");
        ok = false;
    }
    // Keeping the scaled output requires the scaled path.
    {
        Conv2dAttrs a = attrs;
        a.silu_scaled = false;
        a.silu_scaled_keep = true;
        if (!expect_error(ErrorCode::InvalidArgument, [&] {
                Program p(device); p.conv2d(in, wb, bb, out, a);
            })) {
            std::printf("silu_scaled_keep without silu_scaled was not rejected\n");
            ok = false;
        }
    }
    // Residual Add is not supported together with scaled SiLU.
    Tensor big = device.create_feature_tensor(Shape({(int)C, (int)H, (int)W}));
    auto packed16 = device.pack_conv_weight_fp16(std::vector<float>((size_t)C * C, 0.0f), C, C, 1);
    Buffer wb16 = device.allocate(packed16.size() * 2);
    wb16.write(packed16.data(), packed16.size() * 2);
    Buffer bb16 = device.allocate(C * 4);
    std::vector<float> bias16(C, 0.0f); bb16.write(bias16.data(), bias16.size() * 4);
    if (!expect_error(ErrorCode::Unsupported, [&] {
            Program p(device); p.conv2d_add(big, wb16, bb16, big, out, attrs);
        })) {
        std::printf("silu_scaled with residual Add was not rejected\n");
        ok = false;
    }
    return ok;
}

}  // namespace

int main() {
    try {
        rknpu::Device device;
        try {
            device = rknpu::Device::open();
        } catch (const rknpu::Error& error) {
            if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
                error.code() == rknpu::ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk356x(device); skipped) {
            return skipped;
        }
        bool ok = true;
        ok = run_feature_case(device, "scaled dense silu", 16, 16, 8, 8, 3, 1, 1, false, true, 0.05, 0.02) && ok;
        ok = run_feature_case(device, "scaled dense no-bias", 16, 16, 8, 8, 3, 1, 1, false, false, 0.05, 0.02) && ok;
        ok = run_feature_case(device, "scaled depthwise", 16, 16, 8, 8, 3, 1, 1, true, true, 0.05, 0.02) && ok;
        ok = run_feature_case(device, "scaled C8 input", 8, 16, 8, 8, 3, 1, 1, false, true, 0.05, 0.02) && ok;
        ok = run_high_range(device) && ok;
        ok = run_compact_case(device) && ok;
        ok = run_keep_case(device) && ok;
        ok = run_rejections(device) && ok;
        if (!ok) return 1;
        std::printf("scaled SiLU: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "scaled SiLU test failed: %s\n", error.what());
        return 1;
    }
}
