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

float round16(float value) {
    return f16_to_f32(f32_to_f16(value));
}

float pattern(std::size_t i, unsigned mod, unsigned off, float scale) {
    const int v = static_cast<int>((i * 7u + off) % mod) - static_cast<int>(mod / 2u);
    return static_cast<float>(v) * scale;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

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

void depthwise3x3_cpu(const std::vector<float>& in, unsigned C, unsigned H,
                      unsigned W, const std::vector<float>& weight,
                      const std::vector<float>& bias, bool with_silu,
                      std::vector<float>& out) {
    const std::size_t T = static_cast<std::size_t>(H) * W;
    out.assign(static_cast<std::size_t>(C) * T, 0.0f);
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                double sum = bias[c];
                for (int ky = -1; ky <= 1; ++ky) {
                    for (int kx = -1; kx <= 1; ++kx) {
                        const int iy = static_cast<int>(y) + ky;
                        const int ix = static_cast<int>(x) + kx;
                        if (iy < 0 || ix < 0 || iy >= static_cast<int>(H) ||
                            ix >= static_cast<int>(W)) {
                            continue;
                        }
                        const std::size_t w =
                            static_cast<std::size_t>(c) * 9u +
                            static_cast<std::size_t>((ky + 1) * 3 + (kx + 1));
                        sum += static_cast<double>(
                                   in[static_cast<std::size_t>(c) * T +
                                      static_cast<std::size_t>(iy) * W +
                                      static_cast<std::size_t>(ix)]) *
                               static_cast<double>(weight[w]);
                    }
                }
                const float value = static_cast<float>(sum);
                out[static_cast<std::size_t>(c) * T +
                    static_cast<std::size_t>(y) * W + x] =
                    with_silu ? silu(value) : value;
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

rknpu::Tensor run_head_attention(rknpu::Device& device, const rknpu::Tensor& q,
                                 const rknpu::Tensor& k, const rknpu::Tensor& v,
                                 unsigned T, unsigned dim, unsigned hd,
                                 float scale) {
    using rknpu::Buffer;
    using rknpu::DType;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    Tensor q_transposed = device.create_tensor(
        TensorInfo{Shape({static_cast<int>(T), static_cast<int>(dim)}), DType::Float16});
    Buffer q_native = device.allocate(static_cast<std::size_t>(T) * dim * 2u);
    Tensor scores = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor scaled = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor probs = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor probs_t = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor v_t = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(hd), 1}));
    Tensor v_normal = device.create_tensor(
        TensorInfo{Shape({static_cast<int>(hd), static_cast<int>(T)}), DType::Float16});
    Buffer v_t_native = device.allocate(static_cast<std::size_t>(T) * hd * 2u);
    Tensor out = device.create_feature_tensor(Shape({static_cast<int>(hd), static_cast<int>(T), 1}));
    Program program(device);
    program.feature_to_normal(q, q_transposed);
    program.pack_matmul_b_transposed(q_transposed, q_native);
    program.matmul_native_a(k, q_native, scores);
    program.scale(scores, scale, scaled);
    program.softmax(scaled, probs);
    program.transpose_feature(probs, probs_t);
    program.transpose_feature(v, v_t);
    program.feature_to_normal(v_t, v_normal);
    program.pack_matmul_b_transposed(v_normal, v_t_native);
    program.matmul_native_a(probs_t, v_t_native, out);
    program.submit();
    return out;
}

bool run_block(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 128, H = 20, W = 20, T = H * W;
    const unsigned nh = 2, kd = 32, hd = 64;
    // Input feature and qkv 1x1 convolution.
    std::vector<float> x_host(static_cast<std::size_t>(C) * T);
    std::vector<float> x_round(x_host.size());
    for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = pattern(i, 101, 3, 0.01f);
        x_round[i] = round16(x_host[i]);
    }
    Tensor x = device.create_feature_tensor(Shape({C, H, W}));
    device.write_feature(x, x_host);
    std::vector<float> qkv_w_host(256u * C);
    std::vector<float> qkv_w_round(qkv_w_host.size());
    for (std::size_t i = 0; i < qkv_w_host.size(); ++i) {
        qkv_w_host[i] = pattern(i, 41, 5, 0.002f);
        qkv_w_round[i] = round16(qkv_w_host[i]);
    }
    std::vector<std::uint16_t> qkv_packed = device.pack_conv_weight_fp16(qkv_w_host, 256, C, 1);
    Buffer qkv_w = device.allocate(qkv_packed.size() * 2);
    qkv_w.write(qkv_packed.data(), qkv_packed.size() * 2);
    std::vector<float> qkv_bias(256);
    for (std::size_t i = 0; i < qkv_bias.size(); ++i) qkv_bias[i] = pattern(i, 17, 0, 0.01f);
    Buffer qkv_b = device.allocate(qkv_bias.size() * 4);
    qkv_b.write(qkv_bias.data(), qkv_bias.size() * 4);
    Tensor qkv = device.create_feature_tensor(Shape({256, H, W}));
    Conv2dAttrs qkv_attrs;
    qkv_attrs.kernel = 1;
    qkv_attrs.silu = true;
    Program qkv_program(device);
    qkv_program.conv2d(x, qkv_w, qkv_b, qkv, qkv_attrs);
    qkv_program.submit();
    const std::vector<float> qkv_read = device.read_feature(qkv);
    std::vector<float> qkv_ref;
    dense1x1_cpu(x_round, C, H, W, qkv_w_round, qkv_bias, 256, true, qkv_ref);
    bool ok = check_close(qkv_read, qkv_ref, 3e-3f, 2e-3f, "C2PSA qkv conv");

    // Split qkv into per-head q/k/v and concatenate v.
    Tensor q0 = device.create_feature_tensor(Shape({static_cast<int>(kd), H, W}));
    Tensor k0 = device.create_feature_tensor(Shape({static_cast<int>(kd), H, W}));
    Tensor v0 = device.create_feature_tensor(Shape({static_cast<int>(hd), H, W}));
    Tensor q1 = device.create_feature_tensor(Shape({static_cast<int>(kd), H, W}));
    Tensor k1 = device.create_feature_tensor(Shape({static_cast<int>(kd), H, W}));
    Tensor v1 = device.create_feature_tensor(Shape({static_cast<int>(hd), H, W}));
    Tensor vflat = device.create_feature_tensor(Shape({static_cast<int>(nh * hd), H, W}));
    Program split_program(device);
    split_program.split(qkv, {&q0, &k0, &v0, &q1, &k1, &v1});
    split_program.concat({&v0, &v1}, vflat);
    split_program.submit();
    const std::vector<float> vflat_read = device.read_feature(vflat);
    std::vector<float> vflat_expected(vflat_read.size());
    for (unsigned c = 0; c < nh * hd; ++c) {
        const unsigned qkv_channel = c < hd ? (2 * kd + c) : ((2 * kd + hd) + 2 * kd + (c - hd));
        for (unsigned t = 0; t < T; ++t) {
            vflat_expected[static_cast<std::size_t>(c) * T + t] =
                qkv_read[static_cast<std::size_t>(qkv_channel) * T + t];
        }
    }
    ok = check_close(vflat_read, vflat_expected, 1e-3f, 0.0f, "C2PSA vflat split+concat") && ok;

    Tensor q0_t = device.reshape_feature(q0, Shape({static_cast<int>(kd), static_cast<int>(T), 1}));
    Tensor k0_t = device.reshape_feature(k0, Shape({static_cast<int>(kd), static_cast<int>(T), 1}));
    Tensor v0_t = device.reshape_feature(v0, Shape({static_cast<int>(hd), static_cast<int>(T), 1}));
    Tensor q1_t = device.reshape_feature(q1, Shape({static_cast<int>(kd), static_cast<int>(T), 1}));
    Tensor k1_t = device.reshape_feature(k1, Shape({static_cast<int>(kd), static_cast<int>(T), 1}));
    Tensor v1_t = device.reshape_feature(v1, Shape({static_cast<int>(hd), static_cast<int>(T), 1}));
    const float scale = 1.0f / std::sqrt(static_cast<float>(kd));
    const float scale_round = round16(scale);
    Tensor out0 = run_head_attention(device, q0_t, k0_t, v0_t, T, kd, hd, scale);
    Tensor out1 = run_head_attention(device, q1_t, k1_t, v1_t, T, kd, hd, scale);
    const std::vector<float> out0_host = device.read_feature(out0);
    const std::vector<float> out1_host = device.read_feature(out1);
    std::vector<float> out0_ref(static_cast<std::size_t>(hd) * T);
    std::vector<float> out1_ref(static_cast<std::size_t>(hd) * T);
    for (unsigned head = 0; head < nh; ++head) {
        const unsigned base = head * (2 * kd + hd);
        for (unsigned query = 0; query < T; ++query) {
            std::vector<double> p(T);
            double maximum = -1e300;
            for (unsigned key = 0; key < T; ++key) {
                double score = 0.0;
                for (unsigned d = 0; d < kd; ++d) {
                    score += static_cast<double>(
                                 qkv_read[static_cast<std::size_t>(base + d) * T + query]) *
                             static_cast<double>(
                                 qkv_read[static_cast<std::size_t>(base + kd + d) * T + key]);
                }
                score *= static_cast<double>(scale_round);
                p[key] = score;
                maximum = std::max(maximum, score);
            }
            double sum = 0.0;
            for (double& v : p) {
                v = std::exp(v - maximum);
                sum += v;
            }
            for (double& v : p) v /= sum;
            for (unsigned d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (unsigned key = 0; key < T; ++key) {
                    acc += static_cast<double>(
                               qkv_read[static_cast<std::size_t>(base + 2 * kd + d) * T + key]) *
                           p[key];
                }
                (head == 0 ? out0_ref : out1_ref)[static_cast<std::size_t>(d) * T + query] =
                    static_cast<float>(acc);
            }
        }
    }
    ok = check_close(out0_host, out0_ref, 5e-3f, 2e-3f, "C2PSA head0 attention") && ok;
    ok = check_close(out1_host, out1_ref, 5e-3f, 2e-3f, "C2PSA head1 attention") && ok;

    Tensor out0_2d = device.reshape_feature(out0, Shape({static_cast<int>(hd), H, W}));
    Tensor out1_2d = device.reshape_feature(out1, Shape({static_cast<int>(hd), H, W}));
    Tensor vattn = device.create_feature_tensor(Shape({static_cast<int>(nh * hd), H, W}));
    Tensor pe_out = device.create_feature_tensor(Shape({static_cast<int>(nh * hd), H, W}));
    std::vector<float> pe_w_host(static_cast<std::size_t>(nh * hd) * 9u);
    std::vector<float> pe_w_round(pe_w_host.size());
    for (std::size_t i = 0; i < pe_w_host.size(); ++i) {
        pe_w_host[i] = pattern(i, 21, 7, 0.01f);
        pe_w_round[i] = round16(pe_w_host[i]);
    }
    std::vector<std::uint16_t> pe_packed =
        device.pack_depthwise_weight_fp16(pe_w_host, nh * hd, 3);
    Buffer pe_w = device.allocate(pe_packed.size() * 2);
    pe_w.write(pe_packed.data(), pe_packed.size() * 2);
    std::vector<float> pe_bias(nh * hd);
    for (std::size_t i = 0; i < pe_bias.size(); ++i) pe_bias[i] = pattern(i, 9, 0, 0.01f);
    Buffer pe_b = device.allocate(pe_bias.size() * 4);
    pe_b.write(pe_bias.data(), pe_bias.size() * 4);
    Conv2dAttrs pe_attrs;
    pe_attrs.kernel = 3;
    pe_attrs.pad_top = pe_attrs.pad_bottom = pe_attrs.pad_left = pe_attrs.pad_right = 1;
    pe_attrs.depthwise = true;
    pe_attrs.silu = true;
    Program pe_program(device);
    pe_program.concat({&out0_2d, &out1_2d}, vattn);
    pe_program.conv2d(vflat, pe_w, pe_b, pe_out, pe_attrs);
    pe_program.submit();
    const std::vector<float> vattn_read = device.read_feature(vattn);
    const std::vector<float> pe_read = device.read_feature(pe_out);
    std::vector<float> vattn_expected(vattn_read.size());
    for (unsigned c = 0; c < nh * hd; ++c) {
        const std::vector<float>& src = c < hd ? out0_host : out1_host;
        const unsigned local = c < hd ? c : c - hd;
        for (unsigned t = 0; t < T; ++t) {
            vattn_expected[static_cast<std::size_t>(c) * T + t] =
                src[static_cast<std::size_t>(local) * T + t];
        }
    }
    ok = check_close(vattn_read, vattn_expected, 1e-3f, 0.0f, "C2PSA vattn concat") && ok;
    std::vector<float> pe_ref;
    depthwise3x3_cpu(vflat_read, nh * hd, H, W, pe_w_round, pe_bias, true, pe_ref);
    ok = check_close(pe_read, pe_ref, 3e-3f, 2e-3f, "C2PSA pe depthwise") && ok;

    Tensor sum = device.create_feature_tensor(Shape({static_cast<int>(nh * hd), H, W}));
    Program add_program(device);
    add_program.binary(rknpu::BinaryOp::Add, vattn, pe_out, sum);
    add_program.submit();
    const std::vector<float> sum_read = device.read_feature(sum);
    std::vector<float> sum_expected(sum_read.size());
    for (std::size_t i = 0; i < sum_read.size(); ++i) {
        sum_expected[i] = round16(vattn_read[i] + pe_read[i]);
    }
    ok = check_close(sum_read, sum_expected, 1e-3f, 0.0f, "C2PSA attn+pe add") && ok;

    Tensor final_out = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    std::vector<float> proj_w_host(static_cast<std::size_t>(C) * C);
    std::vector<float> proj_w_round(proj_w_host.size());
    for (std::size_t i = 0; i < proj_w_host.size(); ++i) {
        proj_w_host[i] = pattern(i, 31, 2, 0.002f);
        proj_w_round[i] = round16(proj_w_host[i]);
    }
    std::vector<std::uint16_t> proj_packed = device.pack_conv_weight_fp16(proj_w_host, C, C, 1);
    Buffer proj_w = device.allocate(proj_packed.size() * 2);
    proj_w.write(proj_packed.data(), proj_packed.size() * 2);
    std::vector<float> proj_bias(C);
    for (std::size_t i = 0; i < proj_bias.size(); ++i) proj_bias[i] = pattern(i, 13, 0, 0.01f);
    Buffer proj_b = device.allocate(proj_bias.size() * 4);
    proj_b.write(proj_bias.data(), proj_bias.size() * 4);
    Conv2dAttrs proj_attrs;
    proj_attrs.kernel = 1;
    proj_attrs.silu = true;
    Program proj_program(device);
    proj_program.conv2d(sum, proj_w, proj_b, final_out, proj_attrs);
    proj_program.submit();
    const std::vector<float> final_read = device.read_feature(final_out);
    std::vector<float> final_ref;
    dense1x1_cpu(sum_read, C, H, W, proj_w_round, proj_bias, C, true, final_ref);
    ok = check_close(final_read, final_ref, 3e-3f, 2e-3f, "C2PSA proj conv") && ok;

    // PSABlock residual add1, FFN (Conv1x1 with SiLU then Conv1x1 without
    // SiLU), and residual add2.
    Tensor psa_y = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Program add1_program(device);
    add1_program.binary(rknpu::BinaryOp::Add, x, final_out, psa_y);
    add1_program.submit();
    const std::vector<float> psa_y_read = device.read_feature(psa_y);
    std::vector<float> psa_y_expected(psa_y_read.size());
    for (std::size_t i = 0; i < psa_y_expected.size(); ++i) {
        psa_y_expected[i] = round16(x_round[i] + final_read[i]);
    }
    ok = check_close(psa_y_read, psa_y_expected, 1e-3f, 0.0f, "PSABlock add1") && ok;

    std::vector<float> ffn0_w_host(static_cast<std::size_t>(256) * C);
    std::vector<float> ffn0_w_round(ffn0_w_host.size());
    for (std::size_t i = 0; i < ffn0_w_host.size(); ++i) {
        ffn0_w_host[i] = pattern(i, 39, 11, 0.002f);
        ffn0_w_round[i] = round16(ffn0_w_host[i]);
    }
    std::vector<std::uint16_t> ffn0_packed =
        device.pack_conv_weight_fp16(ffn0_w_host, 256, C, 1);
    Buffer ffn0_w = device.allocate(ffn0_packed.size() * 2);
    ffn0_w.write(ffn0_packed.data(), ffn0_packed.size() * 2);
    std::vector<float> ffn0_b(256);
    for (std::size_t i = 0; i < ffn0_b.size(); ++i) ffn0_b[i] = pattern(i, 17, 0, 0.01f);
    Buffer ffn0_b_buf = device.allocate(ffn0_b.size() * 4);
    ffn0_b_buf.write(ffn0_b.data(), ffn0_b.size() * 4);
    Tensor ffn0_out = device.create_feature_tensor(Shape({256, H, W}));
    Conv2dAttrs ffn0_attrs;
    ffn0_attrs.kernel = 1;
    ffn0_attrs.silu = true;
    Program ffn0_program(device);
    ffn0_program.conv2d(psa_y, ffn0_w, ffn0_b_buf, ffn0_out, ffn0_attrs);
    ffn0_program.submit();
    const std::vector<float> ffn0_read = device.read_feature(ffn0_out);
    std::vector<float> ffn0_ref;
    dense1x1_cpu(psa_y_read, C, H, W, ffn0_w_round, ffn0_b, 256, true, ffn0_ref);
    ok = check_close(ffn0_read, ffn0_ref, 3e-3f, 2e-3f, "PSABlock ffn0 conv") && ok;

    std::vector<float> ffn1_w_host(static_cast<std::size_t>(C) * 256);
    std::vector<float> ffn1_w_round(ffn1_w_host.size());
    for (std::size_t i = 0; i < ffn1_w_host.size(); ++i) {
        ffn1_w_host[i] = pattern(i, 37, 7, 0.002f);
        ffn1_w_round[i] = round16(ffn1_w_host[i]);
    }
    std::vector<std::uint16_t> ffn1_packed =
        device.pack_conv_weight_fp16(ffn1_w_host, C, 256, 1);
    Buffer ffn1_w = device.allocate(ffn1_packed.size() * 2);
    ffn1_w.write(ffn1_packed.data(), ffn1_packed.size() * 2);
    std::vector<float> ffn1_b(C);
    for (std::size_t i = 0; i < ffn1_b.size(); ++i) ffn1_b[i] = pattern(i, 13, 0, 0.01f);
    Buffer ffn1_b_buf = device.allocate(ffn1_b.size() * 4);
    ffn1_b_buf.write(ffn1_b.data(), ffn1_b.size() * 4);
    Tensor ffn1_out = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Conv2dAttrs ffn1_attrs;
    ffn1_attrs.kernel = 1;
    ffn1_attrs.silu = false;
    Program ffn1_program(device);
    ffn1_program.conv2d(ffn0_out, ffn1_w, ffn1_b_buf, ffn1_out, ffn1_attrs);
    ffn1_program.submit();
    const std::vector<float> ffn1_read = device.read_feature(ffn1_out);
    std::vector<float> ffn1_ref;
    dense1x1_cpu(ffn0_read, 256, H, W, ffn1_w_round, ffn1_b, C, false, ffn1_ref);
    ok = check_close(ffn1_read, ffn1_ref, 4e-3f, 3e-3f, "PSABlock ffn1 conv") && ok;

    Tensor psa_out = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Program add2_program(device);
    add2_program.binary(rknpu::BinaryOp::Add, psa_y, ffn1_out, psa_out);
    add2_program.submit();
    const std::vector<float> psa_out_read = device.read_feature(psa_out);
    std::vector<float> psa_out_expected(psa_out_read.size());
    for (std::size_t i = 0; i < psa_out_expected.size(); ++i) {
        psa_out_expected[i] = round16(psa_y_read[i] + ffn1_read[i]);
    }
    ok = check_close(psa_out_read, psa_out_expected, 1e-3f, 0.0f, "PSABlock add2") && ok;
    return ok;
}


bool run_c2psa_wrapper(rknpu::Device& device) {
    using rknpu::Buffer;
    using rknpu::Conv2dAttrs;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned C = 256, inner = 128, H = 20, W = 20, T = H * W;
    std::vector<float> x_host(static_cast<std::size_t>(C) * T);
    std::vector<float> x_round(x_host.size());
    for (std::size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = pattern(i, 103, 5, 0.01f);
        x_round[i] = round16(x_host[i]);
    }
    Tensor x = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    device.write_feature(x, x_host);

    std::vector<float> cv1_w_host(static_cast<std::size_t>(C) * C);
    std::vector<float> cv1_w_round(cv1_w_host.size());
    for (std::size_t i = 0; i < cv1_w_host.size(); ++i) {
        cv1_w_host[i] = pattern(i, 41, 3, 0.0015f);
        cv1_w_round[i] = round16(cv1_w_host[i]);
    }
    std::vector<std::uint16_t> cv1_packed = device.pack_conv_weight_fp16(cv1_w_host, C, C, 1);
    Buffer cv1_w = device.allocate(cv1_packed.size() * 2);
    cv1_w.write(cv1_packed.data(), cv1_packed.size() * 2);
    std::vector<float> cv1_b(C);
    for (std::size_t i = 0; i < cv1_b.size(); ++i) cv1_b[i] = pattern(i, 17, 0, 0.01f);
    Buffer cv1_b_buf = device.allocate(cv1_b.size() * 4);
    cv1_b_buf.write(cv1_b.data(), cv1_b.size() * 4);
    Tensor cv1_out = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Conv2dAttrs cv1_attrs;
    cv1_attrs.kernel = 1;
    cv1_attrs.silu = true;
    Program cv1_program(device);
    cv1_program.conv2d(x, cv1_w, cv1_b_buf, cv1_out, cv1_attrs);
    cv1_program.submit();
    const std::vector<float> cv1_read = device.read_feature(cv1_out);
    std::vector<float> cv1_ref;
    dense1x1_cpu(x_round, C, H, W, cv1_w_round, cv1_b, C, true, cv1_ref);
    bool ok = check_close(cv1_read, cv1_ref, 3e-3f, 2e-3f, "C2PSA wrapper cv1 conv");

    Tensor half0 = device.create_feature_tensor(Shape({static_cast<int>(inner), H, W}));
    Tensor half1 = device.create_feature_tensor(Shape({static_cast<int>(inner), H, W}));
    Program split_program(device);
    split_program.split(cv1_out, {&half0, &half1});
    split_program.submit();
    const std::vector<float> half0_read = device.read_feature(half0);
    const std::vector<float> half1_read = device.read_feature(half1);
    std::vector<float> halves_expected = half0_read;
    halves_expected.insert(halves_expected.end(), half1_read.begin(), half1_read.end());
    // The split halves in channel order must reconstruct cv1 exactly.
    std::vector<float> split_expected(static_cast<std::size_t>(C) * T);
    for (unsigned c = 0; c < C; ++c) {
        const std::vector<float>& src = c < inner ? half0_read : half1_read;
        const unsigned local = c < inner ? c : c - inner;
        for (unsigned t = 0; t < T; ++t) {
            split_expected[static_cast<std::size_t>(c) * T + t] =
                src[static_cast<std::size_t>(local) * T + t];
        }
    }
    ok = check_close(split_expected, cv1_read, 1e-3f, 0.0f, "C2PSA wrapper split halves") && ok;

    // Stand-in for the inner PSABlock. The real PSABlock (attention + pe +
    // proj + residual + FFN) is validated by run_block above; here only the
    // C2PSA wrapper's cv1/split/concat/cv2 data flow is exercised.
    std::vector<float> inner_w_host(static_cast<std::size_t>(inner) * inner);
    std::vector<float> inner_w_round(inner_w_host.size());
    for (std::size_t i = 0; i < inner_w_host.size(); ++i) {
        inner_w_host[i] = pattern(i, 29, 7, 0.002f);
        inner_w_round[i] = round16(inner_w_host[i]);
    }
    std::vector<std::uint16_t> inner_packed =
        device.pack_conv_weight_fp16(inner_w_host, inner, inner, 1);
    Buffer inner_w = device.allocate(inner_packed.size() * 2);
    inner_w.write(inner_packed.data(), inner_packed.size() * 2);
    std::vector<float> inner_b(inner);
    for (std::size_t i = 0; i < inner_b.size(); ++i) inner_b[i] = pattern(i, 11, 0, 0.01f);
    Buffer inner_b_buf = device.allocate(inner_b.size() * 4);
    inner_b_buf.write(inner_b.data(), inner_b.size() * 4);
    Tensor inner_out = device.create_feature_tensor(Shape({static_cast<int>(inner), H, W}));
    Conv2dAttrs inner_attrs;
    inner_attrs.kernel = 1;
    inner_attrs.silu = false;
    Program inner_program(device);
    inner_program.conv2d(half1, inner_w, inner_b_buf, inner_out, inner_attrs);
    inner_program.submit();
    const std::vector<float> inner_read = device.read_feature(inner_out);
    std::vector<float> inner_ref;
    dense1x1_cpu(half1_read, inner, H, W, inner_w_round, inner_b, inner, false, inner_ref);
    ok = check_close(inner_read, inner_ref, 4e-3f, 3e-3f, "C2PSA wrapper inner block") && ok;

    Tensor cat = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Program cat_program(device);
    cat_program.concat({&half0, &inner_out}, cat);
    cat_program.submit();
    const std::vector<float> cat_read = device.read_feature(cat);
    std::vector<float> cat_expected(static_cast<std::size_t>(C) * T);
    for (unsigned c = 0; c < C; ++c) {
        const std::vector<float>& src = c < inner ? half0_read : inner_read;
        const unsigned local = c < inner ? c : c - inner;
        for (unsigned t = 0; t < T; ++t) {
            cat_expected[static_cast<std::size_t>(c) * T + t] =
                src[static_cast<std::size_t>(local) * T + t];
        }
    }
    ok = check_close(cat_read, cat_expected, 1e-3f, 0.0f, "C2PSA wrapper concat") && ok;

    std::vector<float> cv2_w_host(static_cast<std::size_t>(C) * C);
    std::vector<float> cv2_w_round(cv2_w_host.size());
    for (std::size_t i = 0; i < cv2_w_host.size(); ++i) {
        cv2_w_host[i] = pattern(i, 43, 9, 0.0015f);
        cv2_w_round[i] = round16(cv2_w_host[i]);
    }
    std::vector<std::uint16_t> cv2_packed = device.pack_conv_weight_fp16(cv2_w_host, C, C, 1);
    Buffer cv2_w = device.allocate(cv2_packed.size() * 2);
    cv2_w.write(cv2_packed.data(), cv2_packed.size() * 2);
    std::vector<float> cv2_b(C);
    for (std::size_t i = 0; i < cv2_b.size(); ++i) cv2_b[i] = pattern(i, 19, 0, 0.01f);
    Buffer cv2_b_buf = device.allocate(cv2_b.size() * 4);
    cv2_b_buf.write(cv2_b.data(), cv2_b.size() * 4);
    Tensor final_out = device.create_feature_tensor(Shape({static_cast<int>(C), H, W}));
    Conv2dAttrs cv2_attrs;
    cv2_attrs.kernel = 1;
    cv2_attrs.silu = true;
    Program cv2_program(device);
    cv2_program.conv2d(cat, cv2_w, cv2_b_buf, final_out, cv2_attrs);
    cv2_program.submit();
    const std::vector<float> final_read = device.read_feature(final_out);
    std::vector<float> final_ref;
    dense1x1_cpu(cat_read, C, H, W, cv2_w_round, cv2_b, C, true, final_ref);
    ok = check_close(final_read, final_ref, 3e-3f, 2e-3f, "C2PSA wrapper cv2 conv") && ok;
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
        const bool ok = run_block(device) && run_c2psa_wrapper(device);
        std::printf("C2PSA attention block + wrapper: %s\n", ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "C2PSA attention block test failed: %s\n", error.what());
        return 1;
    }
}
