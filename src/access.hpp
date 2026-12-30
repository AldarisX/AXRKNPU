// access.hpp - narrowly scoped internal accessors for other library units
#pragma once

#include "rknpu/device.hpp"
#include "state.hpp"

#include <cstdint>
#include <memory>

namespace rknpu::detail {

struct BufferAccess {
    static std::shared_ptr<BufferState> state(const Buffer& buffer) {
        return buffer.state_;
    }
    static uint32_t handle(const Buffer& buffer) {
        return buffer.state_ ? buffer.state_->handle : 0;
    }
    static uint64_t dma_address(const Buffer& buffer) {
        return buffer.state_ ? buffer.state_->dma_addr + buffer.offset_bytes_ : 0;
    }
    static uint64_t object_address(const Buffer& buffer) {
        return buffer.state_ ? buffer.state_->obj_addr : 0;
    }
    static void* host_pointer(const Buffer& buffer) {
        return buffer.state_
                   ? static_cast<void*>(static_cast<std::byte*>(buffer.state_->mapping) +
                                        buffer.offset_bytes_)
                   : nullptr;
    }
    static uint64_t sync_size(const Buffer& buffer) {
        return buffer.state_ ? buffer.state_->user_size : 0;
    }
};

struct DeviceAccess {
    static std::shared_ptr<DeviceState> state(const Device& device) {
        return device.state_;
    }
    static int fd(const Device& device) {
        return device.state_ ? device.state_->fd : -1;
    }
    // Internal allocation entry point for task/command buffers that need
    // driver-specific allocation flags.
    static Buffer allocate(Device& device, std::size_t bytes, uint32_t flags);
    static Buffer allocate(const std::shared_ptr<DeviceState>& device,
                           std::size_t bytes, uint32_t flags);
    // Return a byte-range view of an existing allocation.  Used by internal
    // encoders that split a channel dimension into independent bands.
    static Buffer view(const Buffer& buffer, std::size_t offset_bytes,
                       std::size_t size_bytes) {
        if (!buffer.valid() || offset_bytes > buffer.size_bytes() ||
            size_bytes > buffer.size_bytes() - offset_bytes) {
            throw Error(ErrorCode::InvalidArgument,
                        "buffer view does not fit its parent allocation");
        }
        return Buffer(buffer.state_, buffer.offset_bytes_ + offset_bytes,
                      size_bytes);
    }
};

}  // namespace rknpu::detail
