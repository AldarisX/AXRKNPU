#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "fp16_conv_internal.hpp"
#include "fp16_pool_internal.hpp"
#include "soc_gate.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

// Regression test: a program whose last task is a PPU MaxPool must leave the
// core usable by a following non-PPU program (in a fresh device context).
int main() {
    using rknpu::Buffer;
    using rknpu::Device;
    using rknpu::Error;
    using rknpu::Program;
    try {
        {
            Device device = Device::open();
            if (const int skipped = test_support::skip_unless_rk356x(device);
                skipped) {
                return skipped;
            }
            Buffer in = device.allocate(16u * 8u * 8u * 2u);
            Buffer out = device.allocate(16u * 8u * 8u * 2u);
            std::vector<std::uint8_t> zeros(16u * 8u * 8u * 2u, 0);
            in.write(zeros.data(), zeros.size());
            Program program(device);
            rknpu::detail::encode_fp16_maxpool2d(program, in, out, 8, 8, 16,
                                                 5, 5, 1, 1, 2, 2, 2, 2);
            program.submit();
        }
        {
            Device device = Device::open();
            constexpr unsigned H = 4, W = 4, C = 16, N = 8;
            Buffer in = device.allocate(static_cast<std::size_t>(C / 4) * H * W * 4 * 2);
            Buffer w = device.allocate(static_cast<std::size_t>(N) * C * 2);
            Buffer out = device.allocate(static_cast<std::size_t>(N / 4) * H * W * 4 * 2);
            std::vector<std::uint8_t> zeros(C * H * W * 2, 0);
            in.write(zeros.data(), zeros.size());
            std::vector<std::uint8_t> weight_zeros(N * C * 2, 0);
            w.write(weight_zeros.data(), weight_zeros.size());
            std::vector<std::uint8_t> out_zeros(
                static_cast<std::size_t>(N / 4) * H * W * 4 * 2, 0);
            out.write(out_zeros.data(), out_zeros.size());
            Program program(device);
            rknpu::detail::encode_fp16_conv2d(program, in, w, out, H, W, C, N,
                                              1, 1, 0, 0, 0, 0);
            program.submit();
        }
        std::printf("PPU-last cleanup: next non-PPU job completed\n");
        return 0;
    } catch (const rknpu::Error& error) {
        if (error.code() == rknpu::ErrorCode::DeviceNotFound ||
            error.code() == rknpu::ErrorCode::PermissionDenied) {
            std::printf("skipped: %s\n", error.what());
            return 77;
        }
        std::fprintf(stderr, "PPU cleanup test failed: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "PPU cleanup test failed: %s\n", error.what());
        return 1;
    }
}
