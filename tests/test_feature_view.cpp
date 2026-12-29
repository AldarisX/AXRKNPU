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
#include <vector>

namespace {

float sample(unsigned index) {
    return 0.25f + static_cast<float>((index * 37u + 11u) % 64u) / 64.0f;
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

std::size_t feature_bytes(unsigned c, unsigned h, unsigned w) {
    return static_cast<std::size_t>(c / 4u) * ((h * w + 3u) & ~3u) * 8u;
}

bool check_close(const std::vector<float>& got, const std::vector<float>& expected,
                 float abs_tol, float rel_tol, const char* what) {
    if (got.size() != expected.size()) {
        std::printf("%s: size mismatch (%zu vs %zu)\n", what, got.size(),
                    expected.size());
        return false;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(got[i] - expected[i]);
        if (!(diff <= abs_tol + rel_tol * std::fabs(expected[i]))) {
            std::printf("%s: mismatch at %zu (got %g expected %g)\n", what, i,
                        got[i], expected[i]);
            return false;
        }
    }
    return true;
}

bool test_views_and_io(rknpu::Device& device) {
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned c = 16, h = 16, w = 16;
    const unsigned groups = 4;
    const std::size_t part_bytes = feature_bytes(c, h, w);
    Tensor parent = device.create_feature_tensor(
        Shape({static_cast<int64_t>(c * groups), h, w}));
    std::vector<std::vector<float>> parts(groups,
        std::vector<float>(static_cast<std::size_t>(c) * h * w));
    for (unsigned g = 0; g < groups; ++g) {
        for (std::size_t i = 0; i < parts[g].size(); ++i) {
            parts[g][i] = 0.5f * sample(static_cast<unsigned>(i + 17u * g));
        }
    }
    std::vector<Tensor> views;
    for (unsigned g = 0; g < groups; ++g) {
        views.push_back(device.create_feature_view(
            parent.buffer(), Shape({static_cast<int64_t>(c), h, w}), g * part_bytes));
    }
    for (unsigned g = 0; g < groups; ++g) {
        device.write_feature(views[g], parts[g]);
        if (!check_close(device.read_feature(views[g]), parts[g], 1e-6f, 1e-6f,
                         "feature view roundtrip")) {
            return false;
        }
    }
    // Reading the parent must see all views at their byte offsets.
    const std::vector<float> full = device.read_feature(parent);
    for (unsigned g = 0; g < groups; ++g) {
        for (unsigned ch = 0; ch < c; ++ch) {
            for (unsigned y = 0; y < h; ++y) {
                for (unsigned x = 0; x < w; ++x) {
                    const std::size_t src = ((static_cast<std::size_t>(ch) * h + y) * w) + x;
                    const std::size_t dst =
                        ((static_cast<std::size_t>(g * c + ch) * h + y) * w) + x;
                    if (std::fabs(full[dst] - parts[g][src]) > 1e-6f) {
                        std::printf("feature view parent mismatch at group %u\n", g);
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool test_op_output_to_view(rknpu::Device& device) {
    using rknpu::BinaryOp;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned c = 16, h = 4, w = 4;
    const std::size_t part_bytes = feature_bytes(c, h, w);
    const unsigned groups = 3;
    Tensor parent = device.create_feature_tensor(
        Shape({static_cast<int64_t>(c * groups), h, w}));
    std::vector<float> initial(static_cast<std::size_t>(c * groups) * h * w, 1.0f);
    device.write_feature(parent, initial);

    std::vector<float> a_host(static_cast<std::size_t>(c) * h * w);
    std::vector<float> b_host(a_host.size());
    for (std::size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = sample(static_cast<unsigned>(i));
        b_host[i] = 1.0f + sample(static_cast<unsigned>(i + 5u));
    }
    Tensor a = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor b = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    device.write_feature(a, a_host);
    device.write_feature(b, b_host);

    Tensor view = device.create_feature_view(
        parent.buffer(), Shape({static_cast<int64_t>(c), h, w}), part_bytes);
    Program program(device);
    program.binary(BinaryOp::Add, a, b, view);
    program.submit();
    std::vector<float> expected(a_host.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = a_host[i] + b_host[i];
    }
    if (!check_close(device.read_feature(view), expected, 2e-3f, 2e-3f,
                     "binary output into feature view")) {
        return false;
    }
    const std::vector<float> full = device.read_feature(parent);
    const std::size_t group_elems = static_cast<std::size_t>(c) * h * w;
    for (unsigned g = 0; g < groups; ++g) {
        for (std::size_t i = 0; i < group_elems; ++i) {
            const float want = (g == 1) ? expected[i] : 1.0f;
            const float got = full[static_cast<std::size_t>(g) * group_elems + i];
            if (std::fabs(got - want) > 2e-3f + 2e-3f * std::fabs(want)) {
                std::printf("feature view binary overwrote adjacent region g=%u i=%zu\n",
                            g, i);
                return false;
            }
        }
    }
    return true;
}

bool test_conv_output_to_view(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned c = 16, n = 16, h = 6, w = 6;
    const std::size_t part_bytes = feature_bytes(n, h, w);
    const unsigned groups = 3;
    Tensor parent = device.create_feature_tensor(
        Shape({static_cast<int64_t>(n * groups), h, w}));
    std::vector<float> initial(static_cast<std::size_t>(n * groups) * h * w, -2.0f);
    device.write_feature(parent, initial);

    std::vector<float> input(static_cast<std::size_t>(c) * h * w);
    std::vector<float> weight(static_cast<std::size_t>(n) * c);
    std::vector<float> bias(n);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = sample(static_cast<unsigned>(i)) * 0.5f;
    for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = sample(static_cast<unsigned>(i)) * 0.25f;
    for (unsigned i = 0; i < n; ++i) bias[i] = 0.1f * static_cast<float>(i);
    const std::vector<std::uint16_t> packed = device.pack_conv_weight_fp16(weight, n, c, 1);
    Buffer weight_buffer = device.allocate(packed.size() * sizeof(std::uint16_t));
    weight_buffer.write(packed.data(), packed.size() * sizeof(std::uint16_t));
    Buffer bias_buffer = device.allocate(bias.size() * sizeof(float));
    bias_buffer.write(bias.data(), bias.size() * sizeof(float));

    Tensor in = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    device.write_feature(in, input);
    Tensor plain = device.create_feature_tensor(Shape({static_cast<int64_t>(n), h, w}));
    Tensor view = device.create_feature_view(
        parent.buffer(), Shape({static_cast<int64_t>(n), h, w}), part_bytes);
    Conv2dAttrs attrs;
    attrs.kernel = 1;
    attrs.stride = 1;
    attrs.silu = true;
    Program program(device);
    program.conv2d(in, weight_buffer, bias_buffer, plain, attrs);
    program.conv2d(in, weight_buffer, bias_buffer, view, attrs);
    program.submit();
    const std::vector<float> want = device.read_feature(plain);
    const std::vector<float> got = device.read_feature(view);
    if (!check_close(got, want, 1e-6f, 1e-6f, "conv output into feature view")) {
        return false;
    }
    const std::vector<float> full = device.read_feature(parent);
    const std::size_t group_elems = static_cast<std::size_t>(n) * h * w;
    for (unsigned g = 0; g < groups; ++g) {
        for (std::size_t i = 0; i < group_elems; ++i) {
            const float expected = (g == 1) ? want[i] : -2.0f;
            const float actual = full[static_cast<std::size_t>(g) * group_elems + i];
            if (std::fabs(actual - expected) > 1e-6f) {
                std::printf("feature view conv overwrote adjacent region g=%u i=%zu\n",
                            g, i);
                return false;
            }
        }
    }
    return true;
}

bool test_invalid_views(rknpu::Device& device) {
    using rknpu::ErrorCode;
    using rknpu::Shape;
    using rknpu::Tensor;
    Tensor parent = device.create_feature_tensor(Shape({64, 8, 8}));
    if (!expect_error(ErrorCode::InvalidArgument, [&] {
            device.create_feature_view(parent.buffer(), Shape({16, 8, 8}), 1);
        })) {
        std::printf("unaligned feature view offset was not rejected\n");
        return false;
    }
    if (!expect_error(ErrorCode::InvalidArgument, [&] {
            device.create_feature_view(parent.buffer(), Shape({16, 8, 8}),
                                       parent.bytes());
        })) {
        std::printf("out-of-range feature view offset was not rejected\n");
        return false;
    }
    if (!expect_error(ErrorCode::InvalidArgument, [&] {
            device.create_feature_view(parent.buffer(), Shape({64, 16, 16}), 0);
        })) {
        std::printf("oversized feature view was not rejected\n");
        return false;
    }
    if (!expect_error(ErrorCode::InvalidArgument, [&] {
            device.create_feature_view(rknpu::Buffer(), Shape({16, 8, 8}), 0);
        })) {
        std::printf("invalid feature view buffer was not rejected\n");
        return false;
    }
    return true;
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
        ok = test_views_and_io(device) && ok;
        ok = test_op_output_to_view(device) && ok;
        ok = test_conv_output_to_view(device) && ok;
        ok = test_invalid_views(device) && ok;
        if (!ok) return 1;
        std::printf("feature views: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "feature view test failed: %s\n", error.what());
        return 1;
    }
}
