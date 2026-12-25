#include "rknpu/device.hpp"
#include "rknpu/error.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool expect_invalid_argument(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const rknpu::Error& error) {
        return error.code() == rknpu::ErrorCode::InvalidArgument;
    }
    return false;
}

}  // namespace

int main() {
    using rknpu::Device;
    using rknpu::DType;
    using rknpu::Error;
    using rknpu::Shape;
    using rknpu::TensorInfo;

    try {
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

        const rknpu::DeviceInfo& info = device.info();
        std::printf("opened %s: rknpu driver 0x%x, SoC=%s, NPU cores=%u, IOMMU=%s\n",
                    info.node.c_str(), info.driver_version,
                    rknpu::to_string(info.soc), info.npu_cores,
                    info.iommu_enabled ? "yes" : "no");

        rknpu::Buffer buffer = device.allocate(64);
        require(buffer.valid(), "allocated buffer must be valid");
        require(buffer.size_bytes() >= 64, "allocation must cover the request");
        std::array<std::uint8_t, 64> input{};
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<std::uint8_t>(i ^ 0x5a);
        }
        buffer.write(input.data(), input.size());
        std::array<std::uint8_t, 64> output{};
        buffer.read(output.data(), output.size());
        require(output == input, "buffer round trip");

        require(expect_invalid_argument([&] {
                    buffer.write(input.data(), input.size(), buffer.size_bytes());
                }),
                "out-of-range write must fail");

        TensorInfo fp16_info{Shape({1, 3, 4, 4}), DType::Float16};
        rknpu::Tensor tensor = device.create_tensor(fp16_info);
        require(tensor.valid(), "created tensor must be valid");
        require(tensor.element_count() == 48, "tensor element count");
        std::vector<std::uint16_t> values(48);
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<std::uint16_t>(0x3c00u + i);
        }
        device.write(tensor, values.data());
        std::vector<std::uint16_t> readback(48, 0);
        device.read(tensor, readback.data());
        require(readback == values, "tensor upload/download round trip");

        rknpu::Buffer shared = device.allocate(8192);
        TensorInfo view_info{Shape({8}), DType::Float16};
        rknpu::Tensor view = device.create_tensor(shared, view_info, 32);
        require(view.offset_bytes() == 32, "tensor view offset");
        std::array<std::uint16_t, 8> view_values{};
        for (std::size_t i = 0; i < view_values.size(); ++i) {
            view_values[i] = static_cast<std::uint16_t>(i + 1);
        }
        device.write(view, view_values.data());
        std::array<std::uint16_t, 8> view_readback{};
        device.read(view, view_readback.data());
        require(view_readback == view_values, "tensor view round trip");

        require(expect_invalid_argument([&] {
                    (void)device.create_tensor(shared, view_info, 8192);
                }),
                "out-of-range tensor view must fail");
        std::printf("device smoke test passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "device smoke test failed: %s\n", error.what());
        return 1;
    }
}
