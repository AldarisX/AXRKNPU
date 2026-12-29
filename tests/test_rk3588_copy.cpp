#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

using rknpu::BinaryOp;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

std::vector<float> make_features(unsigned c, unsigned h, unsigned w,
                                 unsigned seed) {
    std::vector<float> data(static_cast<std::size_t>(c) * h * w);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(((i + seed) * 37u + 11u) % 101u) / 16.0f -
                  3.0f;
    }
    return data;
}

bool same_features(const std::vector<float>& got,
                   const std::vector<float>& expected) {
    if (got.size() != expected.size()) return false;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::fabs(got[i] - expected[i]) > 0.0f) {
            std::printf("mismatch [%zu]: got %g expected %g\n", i, got[i],
                        expected[i]);
            return false;
        }
    }
    return true;
}

bool run_concat_case(Device& device, const std::vector<unsigned>& channels,
                     unsigned h, unsigned w) {
    const unsigned total = [&] {
        unsigned sum = 0;
        for (unsigned c : channels) sum += c;
        return sum;
    }();
    std::vector<Tensor> inputs;
    std::vector<std::vector<float>> expected_inputs;
    std::size_t elements = 0;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        Tensor t = device.create_feature_tensor(Shape(
            {static_cast<int>(channels[i]), static_cast<int>(h),
             static_cast<int>(w)}));
        std::vector<float> data = make_features(channels[i], h, w,
                                                static_cast<unsigned>(i * 7));
        device.write_feature(t, data);
        expected_inputs.push_back(std::move(data));
        elements += expected_inputs.back().size();
        inputs.push_back(std::move(t));
    }
    Tensor out = device.create_feature_tensor(
        Shape({static_cast<int>(total), static_cast<int>(h),
               static_cast<int>(w)}));
    Program program(device);
    std::vector<const Tensor*> ptrs;
    for (const Tensor& t : inputs) ptrs.push_back(&t);
    program.concat(ptrs, out);
    program.submit();

    // Expected layout from the concat semantics: channel-major NCHW.
    std::vector<float> expected(elements);
    std::size_t offset = 0;
    for (const auto& data : expected_inputs) {
        std::copy(data.begin(), data.end(), expected.begin() +
                  static_cast<std::ptrdiff_t>(offset));
        offset += data.size();
    }
    const std::vector<float> got = device.read_feature(out);
    const bool ok = same_features(got, expected);
    std::printf("RK3588 concat (%s, %ux%u): %s\n",
                [&] {
                    static char label[64];
                    std::snprintf(label, sizeof(label), "%u channels",
                                  total);
                    return label;
                }(),
                h, w, ok ? "ok" : "FAILED");
    return ok;
}

bool run_split_case(Device& device, const std::vector<unsigned>& channels,
                    unsigned h, unsigned w) {
    const unsigned total = [&] {
        unsigned sum = 0;
        for (unsigned c : channels) sum += c;
        return sum;
    }();
    Tensor input = device.create_feature_tensor(
        Shape({static_cast<int>(total), static_cast<int>(h),
               static_cast<int>(w)}));
    const std::vector<float> input_data = make_features(total, h, w, 3);
    device.write_feature(input, input_data);

    std::vector<Tensor> outputs;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        outputs.push_back(device.create_feature_tensor(Shape(
            {static_cast<int>(channels[i]), static_cast<int>(h),
             static_cast<int>(w)})));
    }
    Program program(device);
    std::vector<const Tensor*> ptrs;
    for (const Tensor& t : outputs) ptrs.push_back(&t);
    program.split(input, ptrs);
    program.submit();

    bool ok = true;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < channels.size(); ++i) {
        const std::size_t count =
            static_cast<std::size_t>(channels[i]) * h * w;
        std::vector<float> expected(input_data.begin() +
                                        static_cast<std::ptrdiff_t>(offset),
                                    input_data.begin() +
                                        static_cast<std::ptrdiff_t>(offset +
                                                                    count));
        offset += count;
        const std::vector<float> got = device.read_feature(outputs[i]);
        if (!same_features(got, expected)) {
            std::printf("RK3588 split segment %zu failed\n", i);
            ok = false;
        }
    }
    std::printf("RK3588 split (%u channels, %ux%u): %s\n", total, h, w,
                ok ? "ok" : "FAILED");
    return ok;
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
        if (const int skipped = test_support::skip_unless_rk3588(device);
            skipped != 0) {
            return skipped;
        }
        bool ok = true;
        ok = run_concat_case(device, {16, 32, 16}, 20, 20) && ok;
        ok = run_concat_case(device, {64, 64}, 40, 40) && ok;
        ok = run_split_case(device, {16, 16, 32}, 20, 20) && ok;
        ok = run_split_case(device, {8, 24}, 80, 80) && ok;
        if (!ok) return 1;
        std::printf("RK3588 copy tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 copy test failed: %s\n", error.what());
        return 1;
    }
}
