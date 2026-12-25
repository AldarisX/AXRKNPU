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
#include <limits>
#include <string>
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

float round16(float value) { return f16_to_f32(f32_to_f16(value)); }

float pattern(std::size_t i, unsigned mod, unsigned off, float scale) {
    const int v = static_cast<int>((i * 7u + off) % mod) - static_cast<int>(mod / 2u);
    return static_cast<float>(v) * scale;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

void dense1x1_cpu(const std::vector<float>& in, unsigned C, unsigned H,
                  unsigned W, const std::vector<float>& weight,
                  const std::vector<float>& bias, unsigned N, bool with_silu,
                  std::vector<float>& out) {
    const std::size_t T = static_cast<std::size_t>(H) * W;
    out.assign(static_cast<std::size_t>(N) * T, 0.0f);
    for (unsigned n = 0; n < N; ++n) {
        for (std::size_t t = 0; t < T; ++t) {
            double sum = bias[n];
            for (unsigned c = 0; c < C; ++c) {
                sum += static_cast<double>(in[static_cast<std::size_t>(c) * T + t]) *
                       static_cast<double>(weight[static_cast<std::size_t>(n) * C + c]);
            }
            out[static_cast<std::size_t>(n) * T + t] =
                with_silu ? silu(static_cast<float>(sum)) : static_cast<float>(sum);
        }
    }
}

void maxpool5_cpu(const std::vector<float>& in, unsigned C, unsigned H,
                  unsigned W, std::vector<float>& out) {
    const std::size_t T = static_cast<std::size_t>(H) * W;
    out.assign(in.size(), -std::numeric_limits<float>::infinity());
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                float best = -std::numeric_limits<float>::infinity();
                for (int ky = -2; ky <= 2; ++ky) {
                    for (int kx = -2; kx <= 2; ++kx) {
                        const int iy = static_cast<int>(y) + ky;
                        const int ix = static_cast<int>(x) + kx;
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                            ix >= static_cast<int>(W)) {
                            continue;
                        }
                        best = std::max(
                            best, in[static_cast<std::size_t>(c) * T +
                                     static_cast<std::size_t>(iy) * W +
                                     static_cast<std::size_t>(ix)]);
                    }
                }
                out[static_cast<std::size_t>(c) * T +
                    static_cast<std::size_t>(y) * W + x] = best;
            }
        }
    }
}

bool check_close(const std::vector<float>& got, const std::vector<float>& expected,
                 float base_tol, float rel_tol, const char* what) {
    float max_error = 0.0f;
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float error = std::fabs(got[i] - expected[i]);
        max_error = std::max(max_error, error);
        if (error > base_tol + rel_tol * std::fabs(expected[i])) {
            if (mismatches < 4) {
                std::printf("%s mismatch %zu: got %g expected %g\n", what, i,
                            got[i], expected[i]);
            }
            ++mismatches;
        }
    }
    std::printf("%s: %zu/%zu mismatches, max error %g\n", what, mismatches,
                got.size(), max_error);
    return mismatches == 0;
}

bool run_block(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::MaxPool2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned Cin = 256, C = 128, Cout = 256, H = 20, W = 20, T = H * W;
    std::vector<float> x_host(static_cast<std::size_t>(Cin) * T);
    std::vector<float> x_round(x_host.size());
    for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = pattern(i, 101, 3, 0.01f);
        x_round[i] = round16(x_host[i]);
    }
    Tensor x = device.create_feature_tensor(Shape({Cin, H, W}));
    device.write_feature(x, x_host);

    std::vector<float> w1_host(static_cast<std::size_t>(C) * Cin);
    std::vector<float> w1_round(w1_host.size());
    for (std::size_t i = 0; i < w1_host.size(); ++i) {
        w1_host[i] = pattern(i, 37, 5, 0.002f);
        w1_round[i] = round16(w1_host[i]);
    }
    std::vector<std::uint16_t> w1_packed = device.pack_conv_weight_fp16(w1_host, C, Cin, 1);
    Buffer w1 = device.allocate(w1_packed.size() * 2);
    w1.write(w1_packed.data(), w1_packed.size() * 2);
    std::vector<float> b1(C);
    for (std::size_t i = 0; i < b1.size(); ++i) b1[i] = pattern(i, 17, 0, 0.01f);
    Buffer b1_buf = device.allocate(b1.size() * 4);
    b1_buf.write(b1.data(), b1.size() * 4);
    Tensor y = device.create_feature_tensor(Shape({C, H, W}));
    Conv2dAttrs conv1_attrs;
    conv1_attrs.kernel = 1;
    conv1_attrs.silu = true;
    Program cv1_program(device);
    cv1_program.conv2d(x, w1, b1_buf, y, conv1_attrs);
    cv1_program.submit();
    const std::vector<float> y_read = device.read_feature(y);
    std::vector<float> y_ref;
    dense1x1_cpu(x_round, Cin, H, W, w1_round, b1, C, true, y_ref);
    bool ok = check_close(y_read, y_ref, 3e-3f, 2e-3f, "SPPF cv1 conv");

    Tensor p1 = device.create_feature_tensor(Shape({C, H, W}));
    Tensor p2 = device.create_feature_tensor(Shape({C, H, W}));
    Tensor p3 = device.create_feature_tensor(Shape({C, H, W}));
    Tensor cat = device.create_feature_tensor(Shape({C * 4u, H, W}));
    MaxPool2dAttrs pool_attrs;
    pool_attrs.kernel_h = pool_attrs.kernel_w = 5;
    pool_attrs.stride_h = pool_attrs.stride_w = 1;
    pool_attrs.pad_top = pool_attrs.pad_bottom = 2;
    pool_attrs.pad_left = pool_attrs.pad_right = 2;
    Program pool_program(device);
    pool_program.max_pool2d(y, p1, pool_attrs);
    pool_program.max_pool2d(p1, p2, pool_attrs);
    pool_program.max_pool2d(p2, p3, pool_attrs);
    pool_program.concat({&y, &p1, &p2, &p3}, cat);
    pool_program.submit();
    const std::vector<float> p1_read = device.read_feature(p1);
    const std::vector<float> p2_read = device.read_feature(p2);
    const std::vector<float> p3_read = device.read_feature(p3);
    const std::vector<float> cat_read = device.read_feature(cat);
    std::vector<float> p1_ref, p2_ref, p3_ref;
    maxpool5_cpu(y_read, C, H, W, p1_ref);
    maxpool5_cpu(p1_ref, C, H, W, p2_ref);
    maxpool5_cpu(p2_ref, C, H, W, p3_ref);
    ok = check_close(p1_read, p1_ref, 1e-3f, 0.0f, "SPPF maxpool1") && ok;
    ok = check_close(p2_read, p2_ref, 1e-3f, 0.0f, "SPPF maxpool2") && ok;
    ok = check_close(p3_read, p3_ref, 1e-3f, 0.0f, "SPPF maxpool3") && ok;
    std::vector<float> cat_ref(cat_read.size());
    for (unsigned branch = 0; branch < 4; ++branch) {
        const std::vector<float>& src = branch == 0 ? y_read
            : branch == 1 ? p1_read : branch == 2 ? p2_read : p3_read;
        for (std::size_t i = 0; i < src.size(); ++i) {
            cat_ref[static_cast<std::size_t>(branch) * src.size() + i] = src[i];
        }
    }
    ok = check_close(cat_read, cat_ref, 1e-3f, 0.0f, "SPPF concat") && ok;

    std::vector<float> w2_host(static_cast<std::size_t>(Cout) * (C * 4u));
    std::vector<float> w2_round(w2_host.size());
    for (std::size_t i = 0; i < w2_host.size(); ++i) {
        w2_host[i] = pattern(i, 43, 9, 0.0015f);
        w2_round[i] = round16(w2_host[i]);
    }
    std::vector<std::uint16_t> w2_packed =
        device.pack_conv_weight_fp16(w2_host, Cout, C * 4u, 1);
    Buffer w2 = device.allocate(w2_packed.size() * 2);
    w2.write(w2_packed.data(), w2_packed.size() * 2);
    std::vector<float> b2(Cout);
    for (std::size_t i = 0; i < b2.size(); ++i) b2[i] = pattern(i, 19, 0, 0.01f);
    Buffer b2_buf = device.allocate(b2.size() * 4);
    b2_buf.write(b2.data(), b2.size() * 4);
    Tensor out = device.create_feature_tensor(Shape({Cout, H, W}));
    Conv2dAttrs conv2_attrs;
    conv2_attrs.kernel = 1;
    conv2_attrs.silu = true;
    Program cv2_program(device);
    cv2_program.conv2d(cat, w2, b2_buf, out, conv2_attrs);
    cv2_program.submit();
    const std::vector<float> out_read = device.read_feature(out);
    std::vector<float> out_ref;
    dense1x1_cpu(cat_read, C * 4u, H, W, w2_round, b2, Cout, true, out_ref);
    ok = check_close(out_read, out_ref, 4e-3f, 3e-3f, "SPPF cv2 conv") && ok;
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
        const bool ok = run_block(device);
        std::printf("SPPF block: %s\n", ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "SPPF block test failed: %s\n", error.what());
        return 1;
    }
}
