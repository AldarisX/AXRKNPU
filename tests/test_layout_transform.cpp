#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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

bool run_layout_case(rknpu::Device& device, const char* name, unsigned C,
                     unsigned H, unsigned W) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    const unsigned T = H * W;
    std::vector<float> host(static_cast<std::size_t>(C) * T);
    std::vector<std::uint16_t> rounded(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<float>(static_cast<int>((i * 17u + 5u) % 61u) - 30) / 8.0f;
        rounded[i] = f32_to_f16(host[i]);
    }
    Tensor feature = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor normal = device.create_tensor(
        TensorInfo{Shape({static_cast<int>(T), static_cast<int>(C)}),
                   rknpu::DType::Float16});
    device.write_feature(feature, host);
    Program to_normal(device);
    to_normal.feature_to_normal(feature, normal);
    to_normal.submit();
    std::vector<std::uint16_t> got_normal(static_cast<std::size_t>(T) * C);
    device.read(normal, got_normal.data());
    std::size_t bad = 0;
    for (unsigned t = 0; t < T; ++t) {
        for (unsigned c = 0; c < C; ++c) {
            const std::uint16_t expected = rounded[static_cast<std::size_t>(c) * T + t];
            if (got_normal[static_cast<std::size_t>(t) * C + c] != expected) ++bad;
        }
    }
    Tensor feature2 = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Program to_feature(device);
    to_feature.normal_to_feature(normal, feature2);
    to_feature.submit();
    const std::vector<float> got_feature = device.read_feature(feature2);
    for (std::size_t i = 0; i < got_feature.size(); ++i) {
        if (f32_to_f16(got_feature[i]) != rounded[i]) ++bad;
    }
    std::printf("layout %s C%u H%u W%u (T=%u): %zu mismatches\n", name, C, H, W,
                T, bad);
    return bad == 0;
}


bool run_transpose_case(rknpu::Device& device, const char* name, unsigned C,
                        unsigned H, unsigned W) {
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    const unsigned T = H * W;
    std::vector<float> host(static_cast<std::size_t>(C) * T);
    std::vector<std::uint16_t> rounded(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<float>(static_cast<int>((i * 11u + 7u) % 53u) - 26) / 8.0f;
        rounded[i] = f32_to_f16(host[i]);
    }
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)}));
    Tensor output = device.create_feature_tensor(
        Shape({static_cast<int>(T), static_cast<int>(C), 1}));
    device.write_feature(input, host);
    Program program(device);
    program.transpose_feature(input, output);
    program.submit();
    const std::vector<float> got = device.read_feature(output);
    std::size_t bad = 0;
    for (unsigned c = 0; c < C; ++c) {
        for (unsigned t = 0; t < T; ++t) {
            const std::uint16_t want = rounded[static_cast<std::size_t>(c) * T + t];
            if (f32_to_f16(got[static_cast<std::size_t>(t) * C + c]) != want) ++bad;
        }
    }
    std::printf("transpose %s C%u H%u W%u (T=%u): %zu mismatches\n", name, C, H,
                W, T, bad);
    return bad == 0;
}

bool run_qk_softmax(rknpu::Device& device, unsigned T, unsigned dim) {
    using rknpu::Buffer;
    using rknpu::DType;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    const unsigned hd = 64u;
    if (T % 16u != 0 || dim % 16u != 0 || T > 1022 || hd % 16u != 0) return false;
    Tensor q = device.create_feature_tensor(Shape({static_cast<int>(dim), static_cast<int>(T), 1}));
    Tensor k = device.create_feature_tensor(Shape({static_cast<int>(dim), static_cast<int>(T), 1}));
    Tensor v = device.create_feature_tensor(Shape({static_cast<int>(hd), static_cast<int>(T), 1}));
    Tensor scores = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor probs = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor probs_t = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(T), 1}));
    Tensor v_t = device.create_feature_tensor(Shape({static_cast<int>(T), static_cast<int>(hd), 1}));
    Tensor out = device.create_feature_tensor(Shape({static_cast<int>(hd), static_cast<int>(T), 1}));
    std::vector<float> q_host(static_cast<std::size_t>(dim) * T);
    std::vector<float> k_host(static_cast<std::size_t>(dim) * T);
    std::vector<float> v_host(static_cast<std::size_t>(hd) * T);
    for (std::size_t i = 0; i < q_host.size(); ++i) {
        q_host[i] = static_cast<float>(static_cast<int>((i * 13u + 3u) % 31u) - 15) / 32.0f;
        k_host[i] = static_cast<float>(static_cast<int>((i * 7u + 9u) % 29u) - 14) / 32.0f;
    }
    for (std::size_t i = 0; i < v_host.size(); ++i) {
        v_host[i] = static_cast<float>(static_cast<int>((i * 5u + 11u) % 27u) - 13) / 24.0f;
    }
    device.write_feature(q, q_host);
    device.write_feature(k, k_host);
    device.write_feature(v, v_host);
    Tensor q_transposed = device.create_tensor(
        TensorInfo{Shape({static_cast<int>(T), static_cast<int>(dim)}), DType::Float16});
    Tensor v_normal = device.create_tensor(
        TensorInfo{Shape({static_cast<int>(hd), static_cast<int>(T)}), DType::Float16});
    Buffer q_native = device.allocate(static_cast<std::size_t>(T) * dim * 2u);
    Buffer v_t_native = device.allocate(static_cast<std::size_t>(T) * hd * 2u);
    Program program(device);
    program.feature_to_normal(q, q_transposed);
    program.pack_matmul_b_transposed(q_transposed, q_native);
    program.matmul_native_a(k, q_native, scores);
    program.softmax(scores, probs);
    program.transpose_feature(probs, probs_t);
    program.transpose_feature(v, v_t);
    program.feature_to_normal(v_t, v_normal);
    program.pack_matmul_b_transposed(v_normal, v_t_native);
    program.matmul_native_a(probs_t, v_t_native, out);
    program.submit();
    const std::vector<float> got_probs = device.read_feature(probs);
    const std::vector<float> got_out = device.read_feature(out);
    std::vector<float> q_round(q_host.size()), k_round(k_host.size()), v_round(v_host.size());
    for (std::size_t i = 0; i < q_host.size(); ++i) {
        q_round[i] = f16_to_f32(f32_to_f16(q_host[i]));
        k_round[i] = f16_to_f32(f32_to_f16(k_host[i]));
    }
    for (std::size_t i = 0; i < v_host.size(); ++i) {
        v_round[i] = f16_to_f32(f32_to_f16(v_host[i]));
    }
    double max_abs = 0.0;
    double max_sum_err = 0.0;
    double max_out_err = 0.0;
    std::vector<double> p_cpu(static_cast<std::size_t>(T) * T);
    for (unsigned query = 0; query < T; ++query) {
        double maximum = -1e300;
        for (unsigned key = 0; key < T; ++key) {
            double score = 0.0;
            for (unsigned d = 0; d < dim; ++d) {
                score += static_cast<double>(k_round[d * T + key]) *
                         static_cast<double>(q_round[d * T + query]);
            }
            p_cpu[static_cast<std::size_t>(query) * T + key] = score;
            if (score > maximum) maximum = score;
        }
        double sum = 0.0;
        for (unsigned key = 0; key < T; ++key) {
            double& value = p_cpu[static_cast<std::size_t>(query) * T + key];
            value = std::exp(value - maximum);
            sum += value;
        }
        double got_sum = 0.0;
        for (unsigned key = 0; key < T; ++key) {
            double& value = p_cpu[static_cast<std::size_t>(query) * T + key];
            value /= sum;
            const double actual = got_probs[static_cast<std::size_t>(query) * T + key];
            max_abs = std::max(max_abs, std::fabs(actual - value));
            got_sum += actual;
        }
        max_sum_err = std::max(max_sum_err, std::fabs(got_sum - 1.0));
    }
    for (unsigned d = 0; d < hd; ++d) {
        for (unsigned query = 0; query < T; ++query) {
            double expected = 0.0;
            for (unsigned key = 0; key < T; ++key) {
                expected += static_cast<double>(v_round[d * T + key]) *
                            p_cpu[static_cast<std::size_t>(query) * T + key];
            }
            const double actual = got_out[static_cast<std::size_t>(d) * T + query];
            max_out_err = std::max(max_out_err, std::fabs(actual - expected));
        }
    }
    std::printf("Attention head T%u dim%u hd%u: prob_abs %g sum_err %g out_err %g\n",
                T, dim, hd, max_abs, max_sum_err, max_out_err);
    return max_abs < 3e-3 && max_sum_err < 5e-3 && max_out_err < 5e-3;
}

bool error_cases(rknpu::Device& device) {
    using rknpu::Error;
    using rknpu::ErrorCode;
    using rknpu::Program;
    using rknpu::Shape;
    using rknpu::Tensor;
    using rknpu::TensorInfo;
    auto expect = [&](ErrorCode code, auto fn) {
        try {
            fn();
        } catch (const Error& error) {
            return error.code() == code;
        }
        return false;
    };
    Tensor f8 = device.create_feature_tensor(Shape({8, 4, 1}));
    Tensor n4x8 = device.create_tensor(
        TensorInfo{Shape({4, 8}), rknpu::DType::Float16});
    bool ok = true;
    ok = expect(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.feature_to_normal(f8, n4x8);
         }) && ok;
    Tensor f32 = device.create_feature_tensor(Shape({32, 5, 1}));
    Tensor n_bad = device.create_tensor(
        TensorInfo{Shape({4, 32}), rknpu::DType::Float16});
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.feature_to_normal(f32, n_bad);
         }) && ok;
    Tensor n4x32 = device.create_tensor(
        TensorInfo{Shape({5, 32}), rknpu::DType::Float16});
    Tensor f_bad = device.create_feature_tensor(Shape({32, 6, 1}));
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.normal_to_feature(n4x32, f_bad);
         }) && ok;
    Tensor t4 = device.create_feature_tensor(Shape({4, 4, 1}));
    Tensor t4out = device.create_feature_tensor(Shape({4, 4, 1}));
    ok = expect(ErrorCode::Unsupported, [&] {
             Program p(device);
             p.transpose_feature(t4, t4out);
         }) && ok;
    Tensor t16 = device.create_feature_tensor(Shape({16, 4, 1}));
    Tensor t16out = device.create_feature_tensor(Shape({4, 16, 1}));
    ok = expect(ErrorCode::InvalidArgument, [&] {
             Program p(device);
             p.transpose_feature(t16, t4out);
         }) && ok;
    return ok;
}

}  // namespace

int main() {
    try {
        using rknpu::Device;
        using rknpu::Error;
        Device device;
        try {
            device = Device::open();
        } catch (const Error& error) {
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
        ok = run_layout_case(device, "non-aligned T", 32, 5, 1) && ok;
        ok = run_layout_case(device, "2D", 32, 2, 3) && ok;
        ok = run_layout_case(device, "attention T", 32, 400, 1) && ok;
        ok = run_layout_case(device, "queries T", 400, 4, 1) && ok;
        ok = run_transpose_case(device, "small", 16, 16, 1) && ok;
        ok = run_transpose_case(device, "blocks2", 4, 4, 2) && ok;
        ok = run_transpose_case(device, "2D", 32, 8, 2) && ok;
        ok = run_transpose_case(device, "64x64", 64, 64, 1) && ok;
        ok = run_transpose_case(device, "64x400", 64, 400, 1) && ok;
        ok = run_transpose_case(device, "400x400", 400, 400, 1) && ok;
        ok = run_qk_softmax(device, 64, 32) && ok;
        ok = run_qk_softmax(device, 400, 32) && ok;
        ok = run_qk_softmax(device, 400, 32) && ok;
        ok = error_cases(device) && ok;
        std::printf("layout transform + attention head: %s\n", ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "layout transform test failed: %s\n", error.what());
        return 1;
    }
}
