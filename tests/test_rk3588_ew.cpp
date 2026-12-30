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

using rknpu::BinaryOp;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Program;
using rknpu::Shape;
using rknpu::Tensor;

const char* op_name(BinaryOp op) {
    switch (op) {
        case BinaryOp::Add: return "add";
        case BinaryOp::Sub: return "sub";
        case BinaryOp::Mul: return "mul";
        case BinaryOp::Div: return "div";
        case BinaryOp::Max: return "max";
    }
    return "?";
}

float reference(BinaryOp op, float a, float b) {
    switch (op) {
        case BinaryOp::Add: return a + b;
        case BinaryOp::Sub: return a - b;
        case BinaryOp::Mul: return a * b;
        case BinaryOp::Div: return a / b;
        case BinaryOp::Max: return a > b ? a : b;
    }
    return 0.0f;
}

bool run_case(Device& device, const char* name, unsigned h, unsigned w,
              unsigned c, BinaryOp op) {
    const std::size_t elements =
        static_cast<std::size_t>(c) * h * w;
    std::vector<float> a(elements);
    std::vector<float> b(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
        // Keep Div away from zero and Mul small enough for FP16 range.
        b[i] = static_cast<float>((i * 53u + 7u) % 89u) / 32.0f - 1.0f;
        if ((i % 89u) == 0u) b[i] = 0.5f;
    }
    Tensor ta = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor tb = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor out = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    device.write_feature(ta, a);
    device.write_feature(tb, b);

    Program program(device);
    program.binary(op, ta, tb, out);
    program.submit();
    const std::vector<float> got = device.read_feature(out);

    int mismatches = 0;
    float max_error = 0.0f;
    for (std::size_t i = 0; i < elements; ++i) {
        const float expected = reference(op, a[i], b[i]);
        const float error = std::fabs(got[i] - expected);
        if (error > max_error) max_error = error;
        const float tol = (op == BinaryOp::Div)
                              ? 2e-2f + 2e-2f * std::fabs(expected)
                              : 1e-3f + 2e-3f * std::fabs(expected);
        if (error > tol) {
            if (mismatches < 4) {
                std::printf("%s mismatch [%zu]: got %g expected %g\n", name,
                            i, got[i], expected);
            }
            ++mismatches;
        }
    }
    const bool ok = mismatches == 0;
    std::printf("RK3588 FP16 EW %s %s (%ux%ux%u): %d/%zu mismatches, "
                "max error %g\n",
                op_name(op), name, h, w, c, mismatches, elements, max_error);
    return ok;
}

bool run_relu_case(Device& device, unsigned h, unsigned w, unsigned c) {
    const std::size_t elements = static_cast<std::size_t>(c) * h * w;
    std::vector<float> a(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
    }
    Tensor ta = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor out = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    device.write_feature(ta, a);
    Program program(device);
    program.relu(ta, out);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    for (std::size_t i = 0; i < elements; ++i) {
        const float expected = a[i] > 0.0f ? a[i] : 0.0f;
        if (std::fabs(got[i] - expected) > 0.0f) ++mismatches;
    }
    std::printf("RK3588 FP16 ReLU (%ux%ux%u): %d/%zu mismatches\n", h, w, c,
                mismatches, elements);
    return mismatches == 0;
}

bool run_sigmoid_case(Device& device, const char* name, unsigned h,
                      unsigned w, unsigned c, bool silu,
                      unsigned core_limit = 0) {
    const std::size_t elements = static_cast<std::size_t>(c) * h * w;
    std::vector<float> a(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
    }
    Tensor ta = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor out = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    device.write_feature(ta, a);
    Program program(device);
    if (core_limit != 0) program.set_core_limit(core_limit);
    if (silu) {
        program.silu(ta, out);
    } else {
        program.sigmoid(ta, out);
    }
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    double max_err = 0.0;
    int mismatches = 0;
    for (std::size_t i = 0; i < elements; ++i) {
        const float x = a[i];
        const float expected = silu ? x / (1.0f + std::exp(-x))
                                    : 1.0f / (1.0f + std::exp(-x));
        const float error = std::fabs(got[i] - expected);
        if (error > max_err) max_err = error;
        if (error > 2e-2f) {
            if (mismatches < 4) {
                std::printf("%s mismatch [%zu]: got %g expected %g\n", name,
                            i, got[i], expected);
            }
            ++mismatches;
        }
    }
    std::printf("RK3588 %s %s (%ux%ux%u): %d/%zu mismatches, max error %g\n",
                silu ? "SiLU" : "Sigmoid", name, h, w, c, mismatches,
                elements, max_err);
    return mismatches == 0;
}

bool run_broadcast_case(Device& device, const char* name, unsigned h,
                        unsigned w, unsigned c, BinaryOp op) {
    const std::size_t elements = static_cast<std::size_t>(c) * h * w;
    std::vector<float> a(elements), vec(c);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<float>((i * 37u + 11u) % 101u) / 16.0f - 3.0f;
    }
    for (std::size_t i = 0; i < c; ++i) {
        vec[i] = static_cast<float>((i * 13u + 5u) % 29u) / 32.0f + 0.25f;
    }
    Tensor ta = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    Tensor out = device.create_feature_tensor(Shape(
        {static_cast<int>(c), static_cast<int>(h), static_cast<int>(w)}));
    device.write_feature(ta, a);
    Tensor tv = device.create_tensor(rknpu::TensorInfo{
        Shape({static_cast<int>(c)}), rknpu::DType::Float16});
    // Build the per-channel vector through the library's feature writer and
    // read back its compact bytes from a [C,1,1] feature.
    Tensor tvf = device.create_feature_tensor(Shape(
        {static_cast<int>(c), 1, 1}));
    device.write_feature(tvf, vec);
    std::vector<std::uint16_t> compact(c);
    tvf.buffer().read(compact.data(), c * 2u);
    device.write(tv, compact.data());
    Program program(device);
    program.binary_broadcast(op, ta, tv, out);
    program.submit();
    const std::vector<float> got = device.read_feature(out);
    int mismatches = 0;
    float max_error = 0.0f;
    for (std::size_t i = 0; i < elements; ++i) {
        const std::size_t ch = i / (static_cast<std::size_t>(h) * w);
        const float expected = reference(op, a[i], vec[ch]);
        const float error = std::fabs(got[i] - expected);
        if (error > max_error) max_error = error;
        const float tol = (op == BinaryOp::Div)
                              ? 2e-2f + 2e-2f * std::fabs(expected)
                              : 1e-3f + 2e-3f * std::fabs(expected);
        if (error > tol) {
            if (mismatches < 4) {
                std::printf("%s broadcast mismatch [%zu]: got %g expected %g\n",
                            op_name(op), i, got[i], expected);
            }
            ++mismatches;
        }
    }
    std::printf("RK3588 FP16 EW broadcast %s %s (%ux%ux%u): %d/%zu "
                "mismatches, max error %g\n",
                op_name(op), name, h, w, c, mismatches, elements, max_error);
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
        std::vector<BinaryOp> ops;
        if (argc > 1) {
            for (const char* wanted : {"add", "sub", "mul", "max", "div"}) {
                if (std::strcmp(argv[1], wanted) == 0) {
                    if (std::strcmp(wanted, "add") == 0) ops.push_back(BinaryOp::Add);
                    if (std::strcmp(wanted, "sub") == 0) ops.push_back(BinaryOp::Sub);
                    if (std::strcmp(wanted, "mul") == 0) ops.push_back(BinaryOp::Mul);
                    if (std::strcmp(wanted, "max") == 0) ops.push_back(BinaryOp::Max);
                    if (std::strcmp(wanted, "div") == 0) ops.push_back(BinaryOp::Div);
                }
            }
        } else {
            ops = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Max,
                   BinaryOp::Div};
        }
        bool ok = !ops.empty();
        for (BinaryOp op : ops) {
            ok = run_case(device, "16x8x8", 8, 8, 16, op) && ok;
            ok = run_case(device, "64x20x20", 20, 20, 64, op) && ok;
            ok = run_case(device, "64x80x80", 80, 80, 64, op) && ok;
            if (op == BinaryOp::Add) {
                ok = run_case(device, "32x160x160", 160, 160, 32, op) && ok;
                ok = run_case(device, "16x160x160", 160, 160, 16, op) && ok;
                ok = run_case(device, "32x80x80", 80, 80, 32, op) && ok;
            }
        }
        ok = run_broadcast_case(device, "16x8x8", 8, 8, 16, BinaryOp::Add) && ok;
        ok = run_broadcast_case(device, "64x20x20", 20, 20, 64, BinaryOp::Mul) && ok;
        ok = run_broadcast_case(device, "64x20x20", 20, 20, 64, BinaryOp::Div) && ok;
        ok = run_broadcast_case(device, "64x100x80", 100, 80, 64, BinaryOp::Mul) && ok;
        ok = run_relu_case(device, 8, 8, 16) && ok;
        ok = run_relu_case(device, 20, 20, 32) && ok;
        ok = run_sigmoid_case(device, "16x8x8", 8, 8, 16, false) && ok;
        ok = run_sigmoid_case(device, "32x20x20", 20, 20, 32, false) && ok;
        ok = run_sigmoid_case(device, "32x8x8", 8, 8, 32, true) && ok;
        ok = run_sigmoid_case(device, "64x80x80", 80, 80, 64, false) && ok;
        ok = run_sigmoid_case(device, "128x40x40", 40, 40, 128, false) && ok;
        ok = run_sigmoid_case(device, "64x80x80_silu", 80, 80, 64, true) && ok;
        ok = run_sigmoid_case(device, "64x80x80_silu_2core", 80, 80, 64, true,
                              2) && ok;
        ok = run_sigmoid_case(device, "64x80x80_silu_1core", 80, 80, 64, true,
                              1) && ok;
        if (!ok) return 1;
        std::printf("RK3588 FP16 EW tests: ok\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 EW test failed: %s\n", error.what());
        return 1;
    }
}
