#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_concat_internal.hpp"
#include "fp16_conv_internal.hpp"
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

unsigned align4(unsigned value) {
    return (value + 3u) & ~3u;
}

float sample_value(unsigned index) {
    return static_cast<float>((index * 37u + 11u) % 101u) / 64.0f - 0.78125f;
}

std::vector<std::uint16_t> pack_input(unsigned h, unsigned w, unsigned channels,
                                      unsigned global_channel_offset,
                                      rknpu::FeatureLayout layout = rknpu::FeatureLayout::Compact) {
    const unsigned plane = layout == rknpu::FeatureLayout::Aligned
        ? align4(h * w) : h * w;
    std::vector<std::uint16_t> data(
        static_cast<std::size_t>(channels / 4) * plane * 4, 0);
    for (unsigned c = 0; c < channels; ++c) {
        for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                const unsigned g = global_channel_offset + c;
                const std::size_t index =
                    static_cast<std::size_t>(c / 4) * plane * 4 +
                    (static_cast<std::size_t>(y) * w + x) * 4 + (c % 4);
                data[index] = f32_to_f16(sample_value((g * h + y) * w + x));
            }
        }
    }
    return data;
}

bool run_concat_case(const char* name, unsigned h, unsigned w,
                     const std::vector<unsigned>& channels,
                     rknpu::FeatureLayout input_layout = rknpu::FeatureLayout::Compact) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    unsigned total = 0;
    for (unsigned c : channels) total += c;
    const unsigned plane = align4(h * w);

    Device device = Device::open();
    std::vector<Buffer> inputs(channels.size());
    std::vector<const Buffer*> input_ptrs;
    input_ptrs.reserve(channels.size());
    unsigned offset = 0;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        const std::vector<std::uint16_t> packed =
            pack_input(h, w, channels[i], offset, input_layout);
        inputs[i] = device.allocate(packed.size() * sizeof(std::uint16_t));
        inputs[i].write(packed.data(), packed.size() * sizeof(std::uint16_t));
        input_ptrs.push_back(&inputs[i]);
        offset += channels[i];
    }
    Buffer output = device.allocate(static_cast<std::size_t>(total / 4) * plane * 4 *
                                    sizeof(std::uint16_t));

    Program program(device);
    rknpu::detail::encode_fp16_concat(program, input_ptrs, channels, output,
                                      h, w, input_layout);
    program.submit();
    std::vector<std::uint16_t> got(static_cast<std::size_t>(total / 4) * plane * 4,
                                   0);
    output.read(got.data(), got.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned c = 0; c < total; ++c) {
        for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
                const std::size_t index =
                    static_cast<std::size_t>(c / 4) * plane * 4 +
                    (static_cast<std::size_t>(y) * w + x) * 4 + (c % 4);
                const float actual = f16_to_f32(got[index]);
                const float expected = sample_value((c * h + y) * w + x);
                if (std::fabs(actual - expected) > 1e-6f) {
                    if (mismatches < 4) {
                        std::printf("%s mismatch c=%u y=%u x=%u: got %g expected %g\n",
                                    name, c, y, x, actual, expected);
                    }
                    ++mismatches;
                }
            }
        }
    }
    std::printf("%s: %d/%u mismatches\n", name, mismatches, total * h * w);
    return mismatches == 0;
}

bool run_split_case(const char* name, unsigned h, unsigned w,
                    const std::vector<unsigned>& channels,
                    rknpu::FeatureLayout input_layout = rknpu::FeatureLayout::Compact) {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    unsigned total = 0;
    for (unsigned c : channels) total += c;
    const unsigned plane = align4(h * w);

    Device device = Device::open();
    const std::vector<std::uint16_t> packed =
        pack_input(h, w, total, 0, input_layout);
    Buffer input = device.allocate(packed.size() * sizeof(std::uint16_t));
    input.write(packed.data(), packed.size() * sizeof(std::uint16_t));
    std::vector<Buffer> outputs(channels.size());
    std::vector<const Buffer*> output_ptrs;
    output_ptrs.reserve(channels.size());
    for (std::size_t i = 0; i < channels.size(); ++i) {
        outputs[i] = device.allocate(static_cast<std::size_t>(channels[i] / 4) * plane * 4 *
                                     sizeof(std::uint16_t));
        output_ptrs.push_back(&outputs[i]);
    }

    Program program(device);
    rknpu::detail::encode_fp16_split(program, input, total, output_ptrs,
                                     channels, h, w, input_layout);
    program.submit();

    int mismatches = 0;
    unsigned global_offset = 0;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        std::vector<std::uint16_t> got(
            static_cast<std::size_t>(channels[i] / 4) * plane * 4, 0);
        outputs[i].read(got.data(), got.size() * sizeof(std::uint16_t));
        for (unsigned c = 0; c < channels[i]; ++c) {
            for (unsigned y = 0; y < h; ++y) {
                for (unsigned x = 0; x < w; ++x) {
                    const std::size_t index =
                        static_cast<std::size_t>(c / 4) * plane * 4 +
                        (static_cast<std::size_t>(y) * w + x) * 4 + (c % 4);
                    const float actual = f16_to_f32(got[index]);
                    const unsigned g = global_offset + c;
                    const float expected = sample_value((g * h + y) * w + x);
                    if (std::fabs(actual - expected) > 1e-6f) {
                        if (mismatches < 4) {
                            std::printf("%s mismatch out=%zu c=%u y=%u x=%u: got %g expected %g\n",
                                        name, i, c, y, x, actual, expected);
                        }
                        ++mismatches;
                    }
                }
            }
        }
        global_offset += channels[i];
    }
    std::printf("%s: %d/%u mismatches\n", name, mismatches, total * h * w);
    return mismatches == 0;
}

bool run_concat_conv_chain() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    constexpr unsigned H = 8, W = 8, C = 32, N = 8;
    const unsigned plane = align4(H * W);

    Device device = Device::open();
    std::vector<Buffer> inputs(2);
    std::vector<const Buffer*> input_ptrs;
    for (unsigned i = 0; i < 2; ++i) {
        const std::vector<std::uint16_t> packed = pack_input(H, W, 16, i * 16);
        inputs[i] = device.allocate(packed.size() * sizeof(std::uint16_t));
        inputs[i].write(packed.data(), packed.size() * sizeof(std::uint16_t));
        input_ptrs.push_back(&inputs[i]);
    }
    Buffer mid = device.allocate(static_cast<std::size_t>(C / 4) * plane * 4 *
                                 sizeof(std::uint16_t));
    std::vector<float> weight_f(N * C, 0.0f);
    std::vector<std::uint16_t> weight_h(
        static_cast<std::size_t>(N / 8) * (C / 16) * 8 * 16, 0);
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned c = 0; c < C; ++c) {
            const float value = (static_cast<float>((n * 7u + c * 3u) % 11u) - 5.0f) *
                                0.125f;
            weight_f[n * C + c] = value;
            const std::size_t index =
                static_cast<std::size_t>(n / 8) * (C / 16) * 8 * 16 +
                static_cast<std::size_t>(c / 16) * 8 * 16 +
                (n % 8) * 16 + (c % 16);
            weight_h[index] = f32_to_f16(value);
        }
    }
    Buffer weight = device.allocate(weight_h.size() * sizeof(std::uint16_t));
    weight.write(weight_h.data(), weight_h.size() * sizeof(std::uint16_t));
    Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * plane * 4 *
                                 sizeof(std::uint16_t));
    Program program(device);
    rknpu::detail::encode_fp16_concat(program, input_ptrs, {16, 16}, mid, H, W);
    rknpu::detail::encode_fp16_conv2d(program, mid, weight, out, H, W, C, N,
                                      1, 1, 0, 0, 0, 0);
    program.submit();
    std::vector<std::uint16_t> got(static_cast<std::size_t>(N / 4) * plane * 4, 0);
    out.read(got.data(), got.size() * sizeof(std::uint16_t));

    int mismatches = 0;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                float expected = 0.0f;
                for (unsigned c = 0; c < C; ++c) {
                    expected += sample_value((c * H + y) * W + x) * weight_f[n * C + c];
                }
                const std::size_t index =
                    static_cast<std::size_t>(n / 4) * plane * 4 +
                    (static_cast<std::size_t>(y) * W + x) * 4 + (n % 4);
                if (std::fabs(f16_to_f32(got[index]) - expected) > 1e-2f) ++mismatches;
            }
        }
    }
    std::printf("Concat->Conv1x1 chain: %d/%u mismatches\n", mismatches, N * H * W);
    return mismatches == 0;
}

bool run_followup_conv() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Program;
    constexpr unsigned H = 4, W = 4, C = 16, N = 8;
    Device device = Device::open();
    Buffer in = device.allocate(static_cast<std::size_t>(C / 4) * H * W * 4 * 2);
    Buffer w = device.allocate(static_cast<std::size_t>(N / 8) * (C / 16) * 8 * 16 * 2);
    Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * H * W * 4 * 2);
    std::vector<std::uint8_t> zeros_in(C * H * W * 2, 0);
    std::vector<std::uint8_t> zeros_w(N * C * 2, 0);
    std::vector<std::uint8_t> zeros_out(N * H * W * 2, 0);
    in.write(zeros_in.data(), zeros_in.size());
    w.write(zeros_w.data(), zeros_w.size());
    out.write(zeros_out.data(), zeros_out.size());
    Program program(device);
    rknpu::detail::encode_fp16_conv2d(program, in, w, out, H, W, C, N,
                                      1, 1, 0, 0, 0, 0);
    program.submit();
    std::printf("non-PPU job after Concat/Split: completed\n");
    return true;
}

}  // namespace

int main() {
    try {
        {
            using rknpu::Device;
            using rknpu::Error;
            try {
                Device probe = Device::open();
                if (const int skipped = test_support::skip_unless_rk356x(probe);
                    skipped) {
                    return skipped;
                }
            } catch (const Error& error) {
                if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
                    error.code() == rknpu::ErrorCode::PermissionDenied) {
                    std::printf("skipped: %s\n", error.what());
                    return 77;
                }
                throw;
            }
        }
        bool ok = true;
        ok = run_concat_case("Concat C16+C16 8x8", 8, 8, {16, 16}) && ok;
        ok = run_concat_case("Concat C32+C32 8x8", 8, 8, {32, 32}) && ok;
        ok = run_concat_case("Concat C16x4 8x8", 8, 8, {16, 16, 16, 16}) && ok;
        ok = run_concat_case("Concat C16+C32+C16 5x5", 5, 5, {16, 32, 16}) && ok;
        ok = run_concat_case("Concat C16+C16 32x32", 32, 32, {16, 16}) && ok;
        ok = run_concat_case("Concat C64+C64 20x20", 20, 20, {64, 64}) && ok;
        ok = run_concat_case("Concat C16+C32+C16 5x5 aligned", 5, 5,
                             {16, 32, 16}, rknpu::FeatureLayout::Aligned) && ok;
        ok = run_split_case("Split C32 -> 16+16 8x8", 8, 8, {16, 16}) && ok;
        ok = run_split_case("Split C64 -> 16x4 8x8", 8, 8, {16, 16, 16, 16}) && ok;
        ok = run_split_case("Split C48 -> 16+32 5x5", 5, 5, {16, 32}) && ok;
        ok = run_split_case("Split C64 -> 32+32 20x20", 20, 20, {32, 32}) && ok;
        ok = run_split_case("Split C48 -> 16+32 5x5 aligned", 5, 5, {16, 32},
                            rknpu::FeatureLayout::Aligned) && ok;
        ok = run_concat_conv_chain() && ok;
        if (!run_followup_conv()) ok = false;
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FP16 Concat/Split test failed: %s\n", error.what());
        return 1;
    }
}
