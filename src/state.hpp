// state.hpp - private shared state behind the public handle types
#pragma once

#include "rknpu/device.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rknpu::arch {
class Architecture;
}

namespace rknpu::detail {

struct DeviceState {
    int fd = -1;
    std::string node;
    DeviceInfo info;
    std::unique_ptr<arch::Architecture> architecture;
    bool ioctl_failed = false;
    std::string failure_reason;

    DeviceState() = default;
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;
    ~DeviceState();

    void close() noexcept;
};

struct BufferState {
    std::shared_ptr<DeviceState> device;
    uint32_t handle = 0;
    uint64_t obj_addr = 0;
    uint64_t dma_addr = 0;
    uint64_t size = 0;       // page-rounded allocation size
    uint64_t user_size = 0;  // requested bytes, also the driver memsync limit
    void* mapping = nullptr;

    BufferState() = default;
    BufferState(const BufferState&) = delete;
    BufferState& operator=(const BufferState&) = delete;
    ~BufferState();

    void destroy() noexcept;
};

struct TensorState {
    TensorInfo info;
    Buffer buffer;
    std::size_t offset_bytes = 0;
    std::size_t byte_size = 0;
    TensorKind kind = TensorKind::Contiguous;
};

}  // namespace rknpu::detail
