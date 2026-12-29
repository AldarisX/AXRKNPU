#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "access.hpp"
#include "arch/machine.hpp"
#include "soc_gate.hpp"
#include "state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

// Exercise the internal Exp LUT stage through the architecture entry point.
// The public Softmax op will use this later; for now this guards the table and
// LUT-domain calibration.
int main() {
    try {
        using rknpu::Device;
        using rknpu::Error;
        using rknpu::ErrorCode;
        using rknpu::Program;
        using rknpu::Shape;
        using rknpu::Tensor;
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
        if (const int skipped = test_support::skip_unless_rk356x(device); skipped) {
            return skipped;
        }
        const unsigned c = 16, h = 4, w = 4;
        Tensor input = device.create_feature_tensor(Shape({16, 4, 4}));
        Tensor output = device.create_feature_tensor(Shape({16, 4, 4}));
        std::vector<float> host(static_cast<std::size_t>(c) * h * w);
        for (std::size_t i = 0; i < host.size(); ++i) {
            host[i] = -6.0f + static_cast<float>(i % 61u) * 0.1f;
        }
        device.write_feature(input, host);
        auto state = rknpu::detail::DeviceAccess::state(device);
        auto run_op = [&](rknpu::arch::ActivationOp op, const char* name) {
            rknpu::arch::ActivationJob job;
            job.input = &input.buffer();
            job.output = &output.buffer();
            job.h = h;
            job.w = w;
            job.c = c;
            job.op = op;
            Program program(device);
            state->architecture->encode_activation(program, job);
            program.submit();
            const std::vector<float> got = device.read_feature(output);
            double max_abs = 0.0;
            double max_rel = 0.0;
            double worst = 0.0;
            const double factor =
                op == rknpu::arch::ActivationOp::Exp2 ? 2.0 : 1.0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                const double expected =
                    std::exp(factor * static_cast<double>(host[i]));
                const double error = std::fabs(static_cast<double>(got[i]) - expected);
                if (error > max_abs) {
                    max_abs = error;
                    worst = host[i];
                }
                if (expected > 1e-6) {
                    max_rel = std::max(max_rel, error / expected);
                }
            }
            std::printf("%s LUT: max_abs=%g max_rel=%g at x=%g\n", name, max_abs,
                        max_rel, worst);
            return max_abs <= 2e-3;
        };
        return (run_op(rknpu::arch::ActivationOp::Exp, "Exp") &&
                run_op(rknpu::arch::ActivationOp::Exp2, "Exp2"))
                   ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Exp LUT test failed: %s\n", error.what());
        return 1;
    }
}
