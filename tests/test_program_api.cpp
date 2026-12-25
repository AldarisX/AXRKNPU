#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <vector>

namespace {

float sample(unsigned index) {
    return 0.25f + static_cast<float>((index * 37u + 11u) % 64u) / 64.0f;
}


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

template <typename Fn>
bool expect_error(rknpu::ErrorCode code, Fn&& fn) {
    try {
        fn();
    } catch (const rknpu::Error& error) {
        return error.code() == code;
    }
    return false;
}

bool test_feature_io(rknpu::Device& device) {
    using rknpu::ErrorCode;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorKind;
    const unsigned c = 16, h = 5, w = 5;
    Tensor tensor = device.create_feature_tensor(Shape({c, h, w}));
    if (tensor.kind() != TensorKind::Feature || tensor.info().dtype != rknpu::DType::Float16) {
        std::printf("feature tensor metadata mismatch\n");
        return false;
    }
    const std::size_t expected_bytes = (c / 4u) * ((h * w + 3u) & ~3u) * 4u * 2u;
    if (tensor.bytes() != expected_bytes) {
        std::printf("feature tensor storage size mismatch: got %zu expected %zu\n",
                    tensor.bytes(), expected_bytes);
        return false;
    }
    std::vector<float> host(c * h * w);
    for (std::size_t i = 0; i < host.size(); ++i) host[i] = sample(static_cast<unsigned>(i));
    device.write_feature(tensor, host);
    const std::vector<float> got = device.read_feature(tensor);
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (std::fabs(got[i] - host[i]) > 1e-6f) {
            std::printf("feature host roundtrip mismatch at %zu\n", i);
            return false;
        }
    }
    std::vector<std::uint16_t> raw(16, 0);
    if (!expect_error(ErrorCode::InvalidArgument, [&] {
            device.write(tensor, raw.data());
        })) {
        std::printf("raw write on a feature tensor was not rejected\n");
        return false;
    }
    return true;
}

std::vector<float> conv_reference(const std::vector<float>& input,
                                  const std::vector<float>& weight,
                                  const std::vector<float>* bias,
                                  unsigned c, unsigned n, unsigned h, unsigned w,
                                  unsigned k, unsigned pad, bool depthwise,
                                  bool silu) {
    const unsigned hout = h + 2 * pad - k + 1;
    const unsigned wout = w + 2 * pad - k + 1;
    std::vector<float> out(static_cast<std::size_t>(n) * hout * wout, 0.0f);
    for (unsigned ch = 0; ch < n; ++ch) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                float sum = 0.0f;
                if (depthwise) {
                    for (unsigned ky = 0; ky < k; ++ky) {
                        for (unsigned kx = 0; kx < k; ++kx) {
                            const int iy = static_cast<int>(oy + ky) - static_cast<int>(pad);
                            const int ix = static_cast<int>(ox + kx) - static_cast<int>(pad);
                            if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                                ix >= static_cast<int>(w)) continue;
                            const float x = input[(static_cast<std::size_t>(ch) * h + iy) * w + ix];
                            const float wt = weight[(static_cast<std::size_t>(ch) * k + ky) * k + kx];
                            sum += x * wt;
                        }
                    }
                } else {
                    for (unsigned ci = 0; ci < c; ++ci) {
                        for (unsigned ky = 0; ky < k; ++ky) {
                            for (unsigned kx = 0; kx < k; ++kx) {
                                const int iy = static_cast<int>(oy + ky) - static_cast<int>(pad);
                                const int ix = static_cast<int>(ox + kx) - static_cast<int>(pad);
                                if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                                    ix >= static_cast<int>(w)) continue;
                                const float x = input[(static_cast<std::size_t>(ci) * h + iy) * w + ix];
                                const float wt = weight[(((static_cast<std::size_t>(ch) * c + ci) * k + ky) * k + kx)];
                                sum += x * wt;
                            }
                        }
                    }
                }
                if (bias != nullptr) sum += (*bias)[ch];
                if (silu) sum = sum / (1.0f + std::exp(-sum));
                out[(static_cast<std::size_t>(ch) * hout + oy) * wout + ox] = sum;
            }
        }
    }
    return out;
}

bool check_close(const std::vector<float>& got, const std::vector<float>& expected,
                 float base_tol, float rel_tol, const char* what) {
    int mismatches = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float error = std::fabs(got[i] - expected[i]);
        const float tolerance = base_tol + rel_tol * std::fabs(expected[i]);
        if (error > tolerance) {
            if (mismatches < 5) {
                std::printf("%s mismatch at %zu: got %g expected %g\n", what, i, got[i], expected[i]);
            }
            ++mismatches;
        }
    }
    std::printf("%s: %d/%zu mismatches\n", what, mismatches, got.size());
    return mismatches == 0;
}

bool test_conv_public(rknpu::Device& device, bool depthwise) {
    using rknpu::Buffer;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::Conv2dAttrs;
    const unsigned c = 16, n = 16, h = 5, w = 5, k = 3, pad = 1;
    const unsigned hout = h + 2 * pad - k + 1;
    const unsigned wout = w + 2 * pad - k + 1;
    std::vector<float> input(static_cast<std::size_t>(c) * h * w);
    const std::size_t weight_count = depthwise
        ? static_cast<std::size_t>(c) * k * k
        : static_cast<std::size_t>(n) * c * k * k;
    std::vector<float> weight(weight_count);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = sample(static_cast<unsigned>(i)) * 0.5f;
    for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = sample(static_cast<unsigned>(i)) * 0.25f;
    std::vector<float> bias(n);
    for (unsigned i = 0; i < n; ++i) bias[i] = 0.125f + static_cast<float>(i) * 0.03125f;

    std::vector<std::uint16_t> packed;
    if (depthwise) {
        packed = device.pack_depthwise_weight_fp16(weight, c, k);
    } else {
        packed = device.pack_conv_weight_fp16(weight, n, c, k);
    }
    Buffer weight_buffer = device.allocate(packed.size() * sizeof(std::uint16_t));
    weight_buffer.write(packed.data(), packed.size() * sizeof(std::uint16_t));
    Buffer bias_buffer = device.allocate(bias.size() * sizeof(float));
    bias_buffer.write(bias.data(), bias.size() * sizeof(float));

    Tensor in = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor out = device.create_feature_tensor(Shape({static_cast<int64_t>(n), hout, wout}));
    device.write_feature(in, input);

    Conv2dAttrs attrs;
    attrs.kernel = k;
    attrs.stride = 1;
    attrs.pad_top = pad;
    attrs.pad_bottom = pad;
    attrs.pad_left = pad;
    attrs.pad_right = pad;
    attrs.depthwise = depthwise;
    attrs.silu = !depthwise;
    Program program(device);
    if (depthwise) {
        program.conv2d(in, weight_buffer, out, attrs);
    } else {
        program.conv2d(in, weight_buffer, bias_buffer, out, attrs);
    }
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    const std::vector<float> expected = conv_reference(
        input, weight, depthwise ? nullptr : &bias, c, n, h, w, k, pad,
        depthwise, attrs.silu);
    return check_close(got, expected, depthwise ? 3e-3f : 1e-2f,
                       depthwise ? 1e-3f : 4e-3f,
                       depthwise ? "Program depthwise conv" : "Program conv+bias+SiLU");
}

bool test_binary_ops(rknpu::Device& device) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::BinaryOp;
    const unsigned c = 16, h = 5, w = 5;
    std::vector<float> a_host(c * h * w), b_host(c * h * w);
    for (std::size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = sample(static_cast<unsigned>(i));
        b_host[i] = 0.05f + sample(static_cast<unsigned>(i + 13u));
    }
    Tensor a = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor b = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor out = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    device.write_feature(a, a_host);
    device.write_feature(b, b_host);
    const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul,
                            BinaryOp::Div, BinaryOp::Max};
    const char* names[] = {"Add", "Sub", "Mul", "Div", "Max"};
    bool ok = true;
    for (int oi = 0; oi < 5; ++oi) {
        Program program(device);
        program.binary(ops[oi], a, b, out);
        program.submit();
        const std::vector<float> got = device.read_feature(out);
        std::vector<float> expected(a_host.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            switch (ops[oi]) {
            case BinaryOp::Add: expected[i] = a_host[i] + b_host[i]; break;
            case BinaryOp::Sub: expected[i] = a_host[i] - b_host[i]; break;
            case BinaryOp::Mul: expected[i] = a_host[i] * b_host[i]; break;
            case BinaryOp::Div: expected[i] = a_host[i] / b_host[i]; break;
            case BinaryOp::Max: expected[i] = a_host[i] > b_host[i] ? a_host[i] : b_host[i]; break;
            }
        }
        const float base = (ops[oi] == BinaryOp::Div) ? 3e-3f : 2e-3f;
        const std::string what = std::string("Program binary ") + names[oi];
        // Reports are noisy only on failure; still print summary for every op.
        if (!check_close(got, expected, base, 2e-3f, what.c_str())) ok = false;
    }
    return ok;
}

bool test_chain_and_pool(rknpu::Device& device) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::MaxPool2dAttrs;
    using rknpu::BinaryOp;
    const unsigned c = 16, h = 5, w = 5;
    std::vector<float> a_host(c * h * w), b_host(c * h * w);
    for (std::size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = sample(static_cast<unsigned>(i));
        b_host[i] = sample(static_cast<unsigned>(i + 7u));
    }
    Tensor a = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor b = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor sum = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor pooled = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    device.write_feature(a, a_host);
    device.write_feature(b, b_host);
    Program program(device);
    program.binary(BinaryOp::Add, a, b, sum);
    MaxPool2dAttrs attrs;
    attrs.kernel_h = 3;
    attrs.kernel_w = 3;
    attrs.stride_h = 1;
    attrs.stride_w = 1;
    attrs.pad_top = 1;
    attrs.pad_bottom = 1;
    attrs.pad_left = 1;
    attrs.pad_right = 1;
    program.max_pool2d(sum, pooled, attrs);
    program.submit();
    const std::vector<float> got = device.read_feature(pooled);
    std::vector<float> expected(a_host.size());
    for (int oy = 0; oy < static_cast<int>(h); ++oy) {
        for (int ox = 0; ox < static_cast<int>(w); ++ox) {
            for (unsigned ch = 0; ch < c; ++ch) {
                float best = -std::numeric_limits<float>::infinity();
                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        const int iy = oy + ky - 1;
                        const int ix = ox + kx - 1;
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                            ix >= static_cast<int>(w)) continue;
                        const float value = a_host[(static_cast<std::size_t>(ch) * h + iy) * w + ix] +
                                            b_host[(static_cast<std::size_t>(ch) * h + iy) * w + ix];
                        if (value > best) best = value;
                    }
                }
                expected[(static_cast<std::size_t>(ch) * h + oy) * w + ox] = best;
            }
        }
    }
    return check_close(got, expected, 2e-3f, 1e-3f, "Program Add->MaxPool chain");
}

bool test_upsample_concat_split(rknpu::Device& device) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    bool ok = true;
    {
        const unsigned c = 16, h = 3, w = 3;
        std::vector<float> input(c * h * w);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = sample(static_cast<unsigned>(i));
        Tensor in = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
        Tensor out = device.create_feature_tensor(Shape({static_cast<int64_t>(c), 2 * h, 2 * w}));
        device.write_feature(in, input);
        Program program(device);
        program.upsample2x(in, out);
        program.submit();
        const std::vector<float> got = device.read_feature(out);
        std::vector<float> expected(static_cast<std::size_t>(c) * 2 * h * 2 * w);
        for (unsigned ch = 0; ch < c; ++ch) {
            for (unsigned y = 0; y < 2 * h; ++y) {
                for (unsigned x = 0; x < 2 * w; ++x) {
                    expected[((static_cast<std::size_t>(ch) * 2 * h + y) * 2 * w + x)] =
                        input[(static_cast<std::size_t>(ch) * h + y / 2) * w + x / 2];
                }
            }
        }
        ok = check_close(got, expected, 1e-6f, 0.0f, "Program upsample2x") && ok;
    }
    {
        const unsigned c1 = 16, c2 = 32, h = 5, w = 5;
        std::vector<float> a_host(c1 * h * w), b_host(c2 * h * w);
        for (std::size_t i = 0; i < a_host.size(); ++i) a_host[i] = sample(static_cast<unsigned>(i));
        for (std::size_t i = 0; i < b_host.size(); ++i) b_host[i] = sample(static_cast<unsigned>(i + 5u));
        Tensor a = device.create_feature_tensor(Shape({static_cast<int64_t>(c1), h, w}));
        Tensor b = device.create_feature_tensor(Shape({static_cast<int64_t>(c2), h, w}));
        Tensor joined = device.create_feature_tensor(Shape({static_cast<int64_t>(c1 + c2), h, w}));
        device.write_feature(a, a_host);
        device.write_feature(b, b_host);
        Program concat_program(device);
        concat_program.concat({&a, &b}, joined);
        concat_program.submit();
        const std::vector<float> joined_got = device.read_feature(joined);
        std::vector<float> joined_expected(static_cast<std::size_t>(c1 + c2) * h * w);
        for (unsigned ch = 0; ch < c1; ++ch)
            for (unsigned i = 0; i < h * w; ++i)
                joined_expected[static_cast<std::size_t>(ch) * h * w + i] = a_host[static_cast<std::size_t>(ch) * h * w + i];
        for (unsigned ch = 0; ch < c2; ++ch)
            for (unsigned i = 0; i < h * w; ++i)
                joined_expected[static_cast<std::size_t>(c1 + ch) * h * w + i] = b_host[static_cast<std::size_t>(ch) * h * w + i];
        ok = check_close(joined_got, joined_expected, 1e-6f, 0.0f, "Program concat") && ok;

        Tensor a2 = device.create_feature_tensor(Shape({static_cast<int64_t>(c1), h, w}));
        Tensor b2 = device.create_feature_tensor(Shape({static_cast<int64_t>(c2), h, w}));
        Program split_program(device);
        split_program.split(joined, {&a2, &b2});
        split_program.submit();
        const std::vector<float> a2_got = device.read_feature(a2);
        const std::vector<float> b2_got = device.read_feature(b2);
        ok = check_close(a2_got, a_host, 1e-6f, 0.0f, "Program split A") && ok;
        ok = check_close(b2_got, b_host, 1e-6f, 0.0f, "Program split B") && ok;
    }
    return ok;
}

std::vector<float> dense_conv_round(const std::vector<float>& input,
                                    const std::vector<float>& weight,
                                    unsigned c, unsigned n, unsigned h,
                                    unsigned w, unsigned k, unsigned pad) {
    const unsigned hout = h + 2 * pad - k + 1;
    const unsigned wout = w + 2 * pad - k + 1;
    std::vector<float> out(static_cast<std::size_t>(n) * hout * wout, 0.0f);
    for (unsigned ch = 0; ch < n; ++ch) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                float sum = 0.0f;
                for (unsigned ci = 0; ci < c; ++ci) {
                    for (unsigned ky = 0; ky < k; ++ky) {
                        for (unsigned kx = 0; kx < k; ++kx) {
                            const int iy = static_cast<int>(oy + ky) - static_cast<int>(pad);
                            const int ix = static_cast<int>(ox + kx) - static_cast<int>(pad);
                            if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                                ix >= static_cast<int>(w)) continue;
                            sum += input[(static_cast<std::size_t>(ci) * h + iy) * w + ix] *
                                   weight[(((static_cast<std::size_t>(ch) * c + ci) * k + ky) * k + kx)];
                        }
                    }
                }
                out[(static_cast<std::size_t>(ch) * hout + oy) * wout + ox] =
                    f16_to_f32(f32_to_f16(sum));
            }
        }
    }
    return out;
}

std::vector<float> maxpool_round(const std::vector<float>& input, unsigned c,
                                 unsigned h, unsigned w, unsigned k, unsigned pad) {
    const unsigned hout = h + 2 * pad - k + 1;
    const unsigned wout = w + 2 * pad - k + 1;
    std::vector<float> out(static_cast<std::size_t>(c) * hout * wout, 0.0f);
    for (unsigned ch = 0; ch < c; ++ch) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                float best = -std::numeric_limits<float>::infinity();
                for (unsigned ky = 0; ky < k; ++ky) {
                    for (unsigned kx = 0; kx < k; ++kx) {
                        const int iy = static_cast<int>(oy + ky) - static_cast<int>(pad);
                        const int ix = static_cast<int>(ox + kx) - static_cast<int>(pad);
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(h) ||
                            ix >= static_cast<int>(w)) continue;
                        best = std::max(best, input[(static_cast<std::size_t>(ch) * h + iy) * w + ix]);
                    }
                }
                out[(static_cast<std::size_t>(ch) * hout + oy) * wout + ox] =
                    f16_to_f32(f32_to_f16(best));
            }
        }
    }
    return out;
}

bool test_feature_chain(rknpu::Device& device) {
    using rknpu::BinaryOp;
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::MaxPool2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned c = 16, h = 8, w = 8, n1 = 32, n2 = 16, k = 3, pad = 1;
    std::vector<float> input(static_cast<std::size_t>(c) * h * w);
    std::vector<float> w1(static_cast<std::size_t>(n1) * c * k * k);
    std::vector<float> w2(static_cast<std::size_t>(n2) * c * k * k);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = sample(static_cast<unsigned>(i)) * 0.5f;
    for (std::size_t i = 0; i < w1.size(); ++i) w1[i] = sample(static_cast<unsigned>(i + 5u)) * 0.125f;
    for (std::size_t i = 0; i < w2.size(); ++i) w2[i] = sample(static_cast<unsigned>(i + 9u)) * 0.125f;
    std::vector<std::uint16_t> w1p = device.pack_conv_weight_fp16(w1, n1, c, k);
    std::vector<std::uint16_t> w2p = device.pack_conv_weight_fp16(w2, n2, c, k);
    Buffer b1 = device.allocate(w1p.size() * 2);
    Buffer b2 = device.allocate(w2p.size() * 2);
    b1.write(w1p.data(), w1p.size() * 2);
    b2.write(w2p.data(), w2p.size() * 2);
    Tensor in = device.create_feature_tensor(Shape({c, h, w}));
    Tensor t1 = device.create_feature_tensor(Shape({n1, h, w}));
    Tensor t2 = device.create_feature_tensor(Shape({n1, h, w}));
    Tensor up = device.create_feature_tensor(Shape({n1, 2 * h, 2 * w}));
    Tensor a = device.create_feature_tensor(Shape({16, 2 * h, 2 * w}));
    Tensor b = device.create_feature_tensor(Shape({16, 2 * h, 2 * w}));
    Tensor sum = device.create_feature_tensor(Shape({16, 2 * h, 2 * w}));
    Tensor out = device.create_feature_tensor(Shape({n2, 2 * h, 2 * w}));
    device.write_feature(in, input);
    Conv2dAttrs conv_attrs;
    conv_attrs.kernel = k;
    conv_attrs.pad_top = conv_attrs.pad_bottom = pad;
    conv_attrs.pad_left = conv_attrs.pad_right = pad;
    MaxPool2dAttrs pool_attrs;
    pool_attrs.kernel_h = 3;
    pool_attrs.kernel_w = 3;
    pool_attrs.stride_h = 1;
    pool_attrs.stride_w = 1;
    pool_attrs.pad_top = pool_attrs.pad_bottom = 1;
    pool_attrs.pad_left = pool_attrs.pad_right = 1;
    Program program(device);
    program.conv2d(in, b1, t1, conv_attrs);
    program.max_pool2d(t1, t2, pool_attrs);
    program.upsample2x(t2, up);
    program.split(up, {&a, &b});
    program.binary(BinaryOp::Add, a, b, sum);
    program.conv2d(sum, b2, out, conv_attrs);
    program.submit();

    std::vector<float> ref_t1 = dense_conv_round(input, w1, c, n1, h, w, k, pad);
    std::vector<float> ref_t2 = maxpool_round(ref_t1, n1, h, w, 3, 1);
    std::vector<float> ref_up(static_cast<std::size_t>(n1) * 2 * h * 2 * w, 0.0f);
    for (unsigned ch = 0; ch < n1; ++ch) {
        for (unsigned y = 0; y < 2 * h; ++y) {
            for (unsigned x = 0; x < 2 * w; ++x) {
                ref_up[(static_cast<std::size_t>(ch) * 2 * h + y) * 2 * w + x] =
                    ref_t2[(static_cast<std::size_t>(ch) * h + y / 2) * w + x / 2];
            }
        }
    }
    std::vector<float> ref_sum(static_cast<std::size_t>(16) * 2 * h * 2 * w, 0.0f);
    for (unsigned ch = 0; ch < 16; ++ch) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(2 * h) * 2 * w; ++i) {
            const std::size_t idx = static_cast<std::size_t>(ch) * 2 * h * 2 * w + i;
            const std::size_t idx_hi = static_cast<std::size_t>(16 + ch) * 2 * h * 2 * w + i;
            ref_sum[idx] = f16_to_f32(f32_to_f16(ref_up[idx] + ref_up[idx_hi]));
        }
    }
    std::vector<float> ref_out = dense_conv_round(ref_sum, w2, c, n2, 2 * h, 2 * w, k, pad);
    return check_close(device.read_feature(out), ref_out, 1e-2f, 3e-3f,
                       "Program feature chain conv-pool-up-split-add-conv");
}

bool test_broadcast_ew(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::BinaryOp;
    using rknpu::DType;
    using rknpu::Error;
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    bool ok = true;
    const unsigned c = 16, h = 5, w = 5;
    Tensor a = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor out = device.create_feature_tensor(Shape({16, 5, 5}));
    std::vector<float> host_a(static_cast<std::size_t>(c) * h * w);
    for (std::size_t i = 0; i < host_a.size(); ++i) {
        host_a[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.25f;
    }
    device.write_feature(a, host_a);
    std::vector<float> channel(c);
    std::vector<std::uint16_t> channel_h(c);
    for (unsigned i = 0; i < c; ++i) {
        channel[i] = static_cast<float>(i % 5u + 1u) * 0.5f;
        channel_h[i] = f32_to_f16(channel[i]);
    }
    Tensor vector_t = device.create_tensor(TensorInfo{Shape({16}), DType::Float16});
    device.write(vector_t, channel_h.data());
    const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Mul, BinaryOp::Div,
                            BinaryOp::Max};
    const char* names[] = {"broadcast Add", "broadcast Mul", "broadcast Div",
                           "broadcast Max"};
    for (int oi = 0; oi < 4; ++oi) {
        Program program(device);
        program.binary_broadcast(ops[oi], a, vector_t, out);
        program.submit();
        const std::vector<float> got = device.read_feature(out);
        std::size_t mismatches = 0;
        float max_error = 0.0f;
        for (unsigned ci = 0; ci < c; ++ci) {
            const float b = f16_to_f32(channel_h[ci]);
            for (unsigned y = 0; y < h; ++y) {
                for (unsigned x = 0; x < w; ++x) {
                    const float av = f16_to_f32(f32_to_f16(host_a[(ci * h + y) * w + x]));
                    float expected = 0.0f;
                    switch (ops[oi]) {
                    case BinaryOp::Add: expected = av + b; break;
                    case BinaryOp::Mul: expected = av * b; break;
                    case BinaryOp::Div: expected = av / b; break;
                    case BinaryOp::Max: expected = std::max(av, b); break;
                    default: break;
                    }
                    const float actual = got[(ci * h + y) * w + x];
                    const float error = std::fabs(actual - expected);
                    if (error > max_error) max_error = error;
                    if (error > 2e-3f + 2e-3f * std::fabs(expected)) {
                        ++mismatches;
                    }
                }
            }
        }
        std::printf("Program %s: %zu/%u mismatches, max error %g\n", names[oi],
                    mismatches, c * h * w, max_error);
        ok = mismatches == 0 && ok;
    }
    // Broadcast subtraction must not silently compute B-A.
    ok = expect_error(ErrorCode::Unsupported, [&] {
             Program program(device);
             program.binary_broadcast(BinaryOp::Sub, a, vector_t, out);
         }) && ok;
    return ok;
}

bool test_bpack(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::DType;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    bool ok = true;
    const unsigned shapes[][2] = {{64, 32}, {16, 8}, {32, 16}, {128, 16}};
    for (const auto& shape : shapes) {
        const unsigned k = shape[0], n = shape[1];
        std::vector<std::uint16_t> src_bits(static_cast<std::size_t>(n) * k);
        for (std::size_t i = 0; i < src_bits.size(); ++i) {
            src_bits[i] = f32_to_f16(sample(static_cast<unsigned>(i)) * 0.25f);
        }
        Tensor src = device.create_tensor(
            TensorInfo{Shape({static_cast<int64_t>(n), static_cast<int64_t>(k)}),
                       DType::Float16});
        device.write(src, src_bits.data());
        Buffer packed = device.allocate(static_cast<std::size_t>(n) * k * 2u);
        Program program(device);
        program.pack_matmul_b_transposed(src, packed);
        program.submit();

        std::vector<float> b_normal(static_cast<std::size_t>(k) * n);
        for (unsigned nn = 0; nn < n; ++nn) {
            for (unsigned kk = 0; kk < k; ++kk) {
                b_normal[static_cast<std::size_t>(kk) * n + nn] =
                    f16_to_f32(src_bits[static_cast<std::size_t>(nn) * k + kk]);
            }
        }
        const std::vector<std::uint16_t> expected_native =
            device.pack_matmul_weight_fp16(b_normal, k, n);
        std::vector<std::uint16_t> got_native(expected_native.size());
        packed.read(got_native.data(), got_native.size() * sizeof(std::uint16_t));
        if (got_native != expected_native) {
            std::printf("B pack native mismatch K%u N%u\n", k, n);
            return false;
        }
        std::printf("Program B-pack K%u N%u: ok\n", k, n);
    }
    return ok;
}

bool test_sigmoid(rknpu::Device& device) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    bool ok = true;
    const unsigned shapes[][3] = {{16, 8, 8}, {16, 5, 5}, {32, 4, 4}};
    for (const auto& shape : shapes) {
        const unsigned c = shape[0], h = shape[1], w = shape[2];
        std::vector<float> input(static_cast<std::size_t>(c) * h * w);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = (static_cast<float>(static_cast<int>(i % 33u) - 16)) * 0.25f;
        }
        Tensor in = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
        Tensor out = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
        device.write_feature(in, input);
        Program program(device);
        program.sigmoid(in, out);
        program.submit();
        const std::vector<float> got = device.read_feature(out);
        std::vector<float> expected(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            expected[i] = 1.0f / (1.0f + std::exp(-input[i]));
        }
        const std::string name = "Program sigmoid C" + std::to_string(c) + " H" +
                                 std::to_string(h) + " W" + std::to_string(w);
        ok = check_close(got, expected, 2e-3f, 1e-3f, name.c_str()) && ok;
    }
    return ok;
}


bool test_silu_relu(rknpu::Device& device) {
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    bool ok = true;
    const unsigned shapes[][3] = {{16, 8, 8}, {16, 5, 5}, {32, 4, 4}};
    for (const auto& shape : shapes) {
        const unsigned c = shape[0], h = shape[1], w = shape[2];
        std::vector<float> input(static_cast<std::size_t>(c) * h * w);
        std::vector<float> rounded(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = (static_cast<float>(static_cast<int>(i % 33u) - 16)) * 0.25f;
            rounded[i] = f16_to_f32(f32_to_f16(input[i]));
        }
        Tensor in = device.create_feature_tensor(
            Shape({static_cast<int64_t>(c), h, w}));
        Tensor silu_out = device.create_feature_tensor(
            Shape({static_cast<int64_t>(c), h, w}));
        Tensor relu_out = device.create_feature_tensor(
            Shape({static_cast<int64_t>(c), h, w}));
        device.write_feature(in, input);
        Program silu_program(device);
        silu_program.silu(in, silu_out);
        silu_program.submit();
        const std::vector<float> silu_got = device.read_feature(silu_out);
        std::vector<float> silu_expected(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            const float x = rounded[i];
            silu_expected[i] = x / (1.0f + std::exp(-x));
        }
        const std::string silu_name = "Program silu C" + std::to_string(c) +
                                       " H" + std::to_string(h) + " W" +
                                       std::to_string(w);
        ok = check_close(silu_got, silu_expected, 3e-3f, 2e-3f,
                         silu_name.c_str()) && ok;
        Program relu_program(device);
        relu_program.relu(in, relu_out);
        relu_program.submit();
        const std::vector<float> relu_got = device.read_feature(relu_out);
        std::vector<float> relu_expected(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            relu_expected[i] = rounded[i] > 0.0f ? rounded[i] : 0.0f;
        }
        const std::string relu_name = "Program relu C" + std::to_string(c) +
                                       " H" + std::to_string(h) + " W" +
                                       std::to_string(w);
        ok = check_close(relu_got, relu_expected, 2e-3f, 0.0f,
                         relu_name.c_str()) && ok;
        Tensor c8 = device.create_feature_tensor(
            Shape({8, static_cast<int64_t>(h), static_cast<int64_t>(w)}));
        Tensor c8_out = device.create_feature_tensor(
            Shape({8, static_cast<int64_t>(h), static_cast<int64_t>(w)}));
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 Program p(device);
                 p.silu(c8, c8_out);
             }) && ok;
        ok = expect_error(ErrorCode::Unsupported, [&] {
                 Program p(device);
                 p.relu(c8, c8_out);
             }) && ok;
    }
    return ok;
}


bool test_reshape_feature(rknpu::Device& device) {
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    Tensor feature = device.create_feature_tensor(Shape({16, 20, 20}));
    std::vector<float> host(16u * 20u * 20u);
    for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = (static_cast<float>(static_cast<int>(i % 29u) - 14)) * 0.25f;
    }
    device.write_feature(feature, host);
    const std::vector<float> original = device.read_feature(feature);
    Tensor flat = device.reshape_feature(feature, Shape({16, 400, 1}));
    const std::vector<float> flat_values = device.read_feature(flat);
    bool ok = flat_values == original;
    Tensor back = device.reshape_feature(flat, Shape({16, 20, 20}));
    ok = (device.read_feature(back) == original) && ok;
    // The reshaped view must be usable by a Program operator.
    Tensor relu_out = device.create_feature_tensor(Shape({16, 400, 1}));
    Program relu_program(device);
    relu_program.relu(flat, relu_out);
    relu_program.submit();
    const std::vector<float> relu_got = device.read_feature(relu_out);
    std::vector<float> relu_expected(original.size());
    for (std::size_t i = 0; i < original.size(); ++i) {
        relu_expected[i] = original[i] > 0.0f ? original[i] : 0.0f;
    }
    ok = check_close(relu_got, relu_expected, 2e-3f, 0.0f,
                     "reshape_feature relu") && ok;
    auto expect = [&](ErrorCode code, auto fn) {
        try {
            fn();
        } catch (const rknpu::Error& error) {
            return error.code() == code;
        }
        return false;
    };
    ok = expect(ErrorCode::InvalidArgument, [&] {
             (void)device.reshape_feature(feature, Shape({16, 10, 10}));
         }) && ok;
    ok = expect(ErrorCode::InvalidArgument, [&] {
             (void)device.reshape_feature(feature, Shape({8, 800, 1}));
         }) && ok;
    ok = expect(ErrorCode::InvalidArgument, [&] {
             (void)device.reshape_feature(feature, Shape({16, 20}));
         }) && ok;
    std::printf("reshape_feature: %s\n", ok ? "ok" : "FAILED");
    return ok;
}


bool test_scale(rknpu::Device& device) {
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    Tensor in = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor out = device.create_feature_tensor(Shape({16, 5, 5}));
    std::vector<float> host(16u * 25u);
    for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = (static_cast<float>(static_cast<int>(i % 41u) - 20)) * 0.25f;
    }
    device.write_feature(in, host);
    Program program(device);
    program.scale(in, 0.125f, out);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    std::vector<float> expected(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) {
        expected[i] = host[i] * 0.125f;
    }
    bool ok = check_close(got, expected, 2e-3f, 0.0f, "Program scale");
    Tensor c8 = device.create_feature_tensor(Shape({8, 5, 5}));
    Tensor c8_out = device.create_feature_tensor(Shape({8, 5, 5}));
    try {
        Program p(device);
        p.scale(c8, 2.0f, c8_out);
        ok = false;
    } catch (const rknpu::Error& error) {
        ok = error.code() == ErrorCode::Unsupported && ok;
    }
    return ok;
}

bool test_errors(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::DType;
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    using rknpu::BinaryOp;
    bool ok = true;
    Tensor raw = device.create_tensor(TensorInfo{Shape({16, 5, 5}), DType::Float16});
    Tensor feature = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor wrong = device.create_feature_tensor(Shape({16, 6, 6}));
    ok = expect_error(ErrorCode::Unsupported, [&] {
             (void)device.create_feature_tensor(Shape({6, 5, 5}));
         }) && ok;
    ok = expect_error(ErrorCode::InvalidState, [&] {
             Program p(device);
             p.submit();
         }) && ok;
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Tensor sig_out_wrong = device.create_feature_tensor(Shape({16, 6, 6}));
             Program p(device);
             p.sigmoid(feature, sig_out_wrong);
         }) && ok;
    Buffer pack_dst = device.allocate(64 * 16 * 2);
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.pack_matmul_b_transposed(feature, pack_dst);
         }) && ok;
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.binary(BinaryOp::Add, raw, raw, raw);
         }) && ok;
    // Wrong output shape for a 3x3 pad-1 conv on a 5x5 input.
    std::vector<float> w_host(8 * 16 * 3 * 3, 0.0f);
    std::vector<std::uint16_t> w_packed = device.pack_conv_weight_fp16(w_host, 8, 16, 3);
    Buffer w = device.allocate(w_packed.size() * sizeof(std::uint16_t));
    w.write(w_packed.data(), w_packed.size() * sizeof(std::uint16_t));
    Conv2dAttrs attrs;
    attrs.kernel = 3;
    attrs.stride = 1;
    attrs.pad_top = 1;
    attrs.pad_bottom = 1;
    attrs.pad_left = 1;
    attrs.pad_right = 1;
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.conv2d(feature, w, wrong, attrs);
         }) && ok;
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Conv2dAttrs bad = attrs;
             bad.kernel = 0;
             Program p(device);
             p.conv2d(feature, w, feature, bad);
         }) && ok;

    Tensor pool_out_wrong = device.create_feature_tensor(Shape({16, 4, 4}));
    rknpu::MaxPool2dAttrs pool_attrs;
    pool_attrs.kernel_h = 3;
    pool_attrs.kernel_w = 3;
    pool_attrs.stride_h = 1;
    pool_attrs.stride_w = 1;
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.max_pool2d(feature, pool_out_wrong, pool_attrs);
         }) && ok;

    Tensor up_in = device.create_feature_tensor(Shape({16, 3, 3}));
    Tensor up_out_wrong = device.create_feature_tensor(Shape({16, 5, 5}));
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.upsample2x(up_in, up_out_wrong);
         }) && ok;

    Tensor concat_a = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor concat_b = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor concat_wrong = device.create_feature_tensor(Shape({48, 5, 5}));
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.concat({&concat_a, &concat_b}, concat_wrong);
         }) && ok;

    Tensor split_in = device.create_feature_tensor(Shape({32, 5, 5}));
    Tensor split_a = device.create_feature_tensor(Shape({16, 5, 5}));
    Tensor split_b = device.create_feature_tensor(Shape({8, 5, 5}));
    ok = expect_error(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.split(split_in, {&split_a, &split_b});
         }) && ok;

    return ok;
}

bool test_reuse_and_clear(rknpu::Device& device) {
    using rknpu::BinaryOp;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned c = 16, h = 5, w = 5;
    Tensor a = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor b = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    Tensor out = device.create_feature_tensor(Shape({static_cast<int64_t>(c), h, w}));
    std::vector<float> ah(c * h * w), bh(c * h * w);
    for (std::size_t i = 0; i < ah.size(); ++i) {
        ah[i] = sample(static_cast<unsigned>(i));
        bh[i] = sample(static_cast<unsigned>(i + 3u));
    }
    device.write_feature(a, ah);
    device.write_feature(b, bh);
    Program program(device);
    program.binary(BinaryOp::Add, a, b, out);
    program.submit();
    std::vector<float> expected(ah.size());
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = ah[i] + bh[i];
    bool ok = check_close(device.read_feature(out), expected, 2e-3f, 1e-3f,
                          "Program resubmit first");
    for (std::size_t i = 0; i < ah.size(); ++i) {
        ah[i] = sample(static_cast<unsigned>(i + 11u));
        bh[i] = sample(static_cast<unsigned>(i + 17u));
    }
    device.write_feature(a, ah);
    device.write_feature(b, bh);
    program.submit();
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = ah[i] + bh[i];
    ok = check_close(device.read_feature(out), expected, 2e-3f, 1e-3f,
                     "Program resubmit after rewriting inputs") && ok;
    program.clear();
    if (!program.empty()) {
        std::printf("Program::clear did not empty the program\n");
        return false;
    }
    program.binary(BinaryOp::Mul, a, b, out);
    program.submit();
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = ah[i] * bh[i];
    ok = check_close(device.read_feature(out), expected, 2e-3f, 1e-3f,
                     "Program after clear") && ok;
    return ok;
}

bool test_unsupported_geometry(rknpu::Device& device) {
    using rknpu::BinaryOp;
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::DType;
    using rknpu::ErrorCode;
    using rknpu::MaxPool2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    bool ok = true;
    // Conv: C=12 is still outside the supported C=8/C%16 dense tails.
    Tensor c8_in = device.create_feature_tensor(Shape({8, 5, 5}));
    Tensor c8_out = device.create_feature_tensor(Shape({8, 5, 5}));
    Tensor c12_in = device.create_feature_tensor(Shape({12, 5, 5}));
    Buffer small_weight = device.allocate(4096);
    Conv2dAttrs conv_attrs;
    conv_attrs.kernel = 3;
    conv_attrs.pad_top = conv_attrs.pad_bottom = 1;
    conv_attrs.pad_left = conv_attrs.pad_right = 1;
    ok = expect_error(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.conv2d(c12_in, small_weight, c8_out, conv_attrs);
         }) && ok;

    // MaxPool: kernels/stride above the observed RK3566 PPU limit of 8 are
    // rejected by the backend.
    Tensor pool_in = device.create_feature_tensor(Shape({16, 10, 10}));
    Tensor pool_out = device.create_feature_tensor(Shape({16, 2, 2}));
    MaxPool2dAttrs pool_attrs;
    pool_attrs.kernel_h = 9;
    pool_attrs.kernel_w = 9;
    ok = expect_error(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.max_pool2d(pool_in, pool_out, pool_attrs);
         }) && ok;

    // Binary: C8 is not supported by the EW encoder (C % 16 requirement).
    Tensor bin_out = device.create_feature_tensor(Shape({8, 5, 5}));
    ok = expect_error(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.binary(BinaryOp::Add, c8_in, c8_in, bin_out);
         }) && ok;

    // Concat: segments must be multiples of 16 channels.
    Tensor concat_out = device.create_feature_tensor(Shape({16, 5, 5}));
    ok = expect_error(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.concat({&c8_in, &c8_in}, concat_out);
         }) && ok;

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
        ok = test_feature_io(device) && ok;
        ok = test_conv_public(device, false) && ok;
        ok = test_conv_public(device, true) && ok;
        ok = test_binary_ops(device) && ok;
        ok = test_chain_and_pool(device) && ok;
        ok = test_upsample_concat_split(device) && ok;
        ok = test_errors(device) && ok;
        ok = test_feature_chain(device) && ok;
        ok = test_sigmoid(device) && ok;
        ok = test_silu_relu(device) && ok;
        ok = test_bpack(device) && ok;
        ok = test_broadcast_ew(device) && ok;
        ok = test_reuse_and_clear(device) && ok;
        ok = test_reshape_feature(device) && ok;
        ok = test_scale(device) && ok;
        ok = test_unsupported_geometry(device) && ok;
        if (!ok) return 1;
        std::printf("public Program API: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "public Program API test failed: %s\n", error.what());
        return 1;
    }
}
