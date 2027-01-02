#include "rknpu/device.hpp"

#include "access.hpp"
#include "arch/machine.hpp"
#include "soc.hpp"
#include "state.hpp"
#include "uapi.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <glob.h>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace rknpu {

namespace {

using detail::BufferState;
using detail::DeviceState;
using detail::RknpuAction;
using detail::RknpuMemCreate;
using detail::RknpuMemDestroy;
using detail::RknpuMemMap;
using detail::RknpuTask;
using detail::RknpuSubmit;

struct DrmVersion {
    int major;
    int minor;
    int patchlevel;
    std::size_t name_len;
    char* name;
    std::size_t date_len;
    char* date;
    std::size_t desc_len;
    char* desc;
};

constexpr unsigned long kIoctlDrmVersion = detail::iowr<DrmVersion>(0x00);

std::string errno_message(const std::string& what, int error) {
    return what + ": " + std::strerror(error);
}

[[noreturn]] void throw_ioctl(const std::string& what, int error) {
    const ErrorCode code =
        (error == ENOMEM) ? ErrorCode::OutOfMemory : ErrorCode::DeviceIo;
    throw Error(code, errno_message(what, error));
}

void close_fd(int fd) noexcept {
    if (fd >= 0) {
        ::close(fd);
    }
}

void destroy_raw(const std::shared_ptr<DeviceState>& device, uint32_t handle,
                 uint64_t obj_addr) noexcept {
    if (!device || device->fd < 0 || handle == 0) {
        return;
    }
    RknpuMemDestroy request{};
    request.handle = handle;
    request.obj_addr = obj_addr;
    (void)::ioctl(device->fd, detail::kIoctlMemDestroy, &request);
}

std::size_t page_size() {
    const long value = ::sysconf(_SC_PAGESIZE);
    return (value > 0) ? static_cast<std::size_t>(value) : 4096u;
}

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0 || value > std::numeric_limits<std::uint64_t>::max() - (alignment - 1)) {
        throw Error(ErrorCode::InvalidArgument, "allocation size overflows");
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

std::shared_ptr<DeviceState> open_node(const std::string& node, Soc soc_override) {
    const int raw_fd = ::open(node.c_str(), O_RDWR | O_CLOEXEC);
    if (raw_fd < 0) {
        const int error = errno;
        if (error == EACCES || error == EPERM) {
            throw Error(ErrorCode::PermissionDenied,
                        errno_message("cannot open " + node, error));
        }
        if (error == ENOENT || error == ENODEV || error == ENXIO) {
            throw Error(ErrorCode::DeviceNotFound,
                        errno_message("cannot open " + node, error));
        }
        throw Error(ErrorCode::DeviceIo, errno_message("cannot open " + node, error));
    }

    auto fail = [&](ErrorCode code, const std::string& message) -> void {
        close_fd(raw_fd);
        throw Error(code, message);
    };

    char name[64]{};
    DrmVersion version{};
    version.name_len = sizeof(name);
    version.name = name;
    if (::ioctl(raw_fd, kIoctlDrmVersion, &version) < 0) {
        fail(ErrorCode::DeviceNotFound,
             errno_message("cannot query DRM driver on " + node, errno));
    }
    if (std::strncmp(name, "rknpu", 5) != 0) {
        fail(ErrorCode::DeviceNotFound, node + " is not an rknpu render node");
    }

    RknpuAction action{};
    action.flags = detail::kActionGetDriverVersion;
    if (::ioctl(raw_fd, detail::kIoctlAction, &action) < 0) {
        fail(ErrorCode::DeviceIo,
             errno_message("cannot query RKNPU driver version on " + node, errno));
    }
    const uint32_t driver_version = action.value;

    bool iommu_enabled = false;
    action = RknpuAction{};
    action.flags = detail::kActionGetIommuEnabled;
    if (::ioctl(raw_fd, detail::kIoctlAction, &action) == 0) {
        iommu_enabled = action.value != 0;
    } else if (errno != ENOTTY && errno != EINVAL) {
        fail(ErrorCode::DeviceIo,
             errno_message("cannot query RKNPU IOMMU state on " + node, errno));
    }

    const Soc soc =
        (soc_override != Soc::Unknown) ? soc_override : detail::detect_host_soc();
    auto architecture = arch::make_architecture(soc);

    auto state = std::make_shared<DeviceState>();
    state->fd = raw_fd;
    state->node = node;
    state->info.node = node;
    state->info.soc = soc;
    state->info.npu_cores = architecture->profile().cores;
    state->info.drm_major = version.major;
    state->info.drm_minor = version.minor;
    state->info.drm_patchlevel = version.patchlevel;
    state->info.driver_version = driver_version;
    state->info.iommu_enabled = iommu_enabled;
    state->architecture = std::move(architecture);
    return state;
}

std::shared_ptr<BufferState> allocate_buffer(const std::shared_ptr<DeviceState>& device,
                                             std::size_t bytes, uint32_t flags) {
    if (!device || device->fd < 0) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    if (bytes == 0) {
        throw Error(ErrorCode::InvalidArgument, "cannot allocate an empty buffer");
    }

    const std::uint64_t rounded = round_up(bytes, page_size());
    if (rounded > std::numeric_limits<uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "buffer exceeds the driver's 32-bit size range");
    }

    std::uint32_t alloc_flags = 0;
    std::uint32_t alloc_core_mask = 0;
    if (device->architecture) {
        const arch::MachineProfile& profile = device->architecture->profile();
        alloc_flags = profile.mem_alloc_flags;
        alloc_core_mask = profile.mem_core_mask;
    }
    RknpuMemCreate create{};
    create.flags = flags | alloc_flags;
    create.size = rounded;
    create.iommu_domain_id = 0;
    create.core_mask = alloc_core_mask;
    if (::ioctl(device->fd, detail::kIoctlMemCreate, &create) < 0) {
        throw_ioctl("RKNPU memory allocation failed", errno);
    }
    if (create.handle == 0 || create.size == 0) {
        destroy_raw(device, create.handle, create.obj_addr);
        throw Error(ErrorCode::DeviceIo, "RKNPU returned an invalid memory allocation");
    }

    // Register values are 32-bit, so command streams can only name addresses in
    // the low 4 GiB window. The vendor runtime on RK3566 stays inside it too.
    constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;
    if (create.dma_addr > kAddressLimit ||
        create.size > kAddressLimit - create.dma_addr) {
        destroy_raw(device, create.handle, create.obj_addr);
        throw Error(ErrorCode::Unsupported,
                    "RKNPU buffer was allocated outside the 32-bit command window");
    }

    RknpuMemMap map{};
    map.handle = create.handle;
    if (::ioctl(device->fd, detail::kIoctlMemMap, &map) < 0) {
        const int error = errno;
        destroy_raw(device, create.handle, create.obj_addr);
        throw_ioctl("RKNPU memory map failed", error);
    }

    void* const mapping =
        ::mmap(nullptr, static_cast<std::size_t>(create.size),
               PROT_READ | PROT_WRITE, MAP_SHARED, device->fd,
               static_cast<off_t>(map.offset));
    if (mapping == MAP_FAILED) {
        const int error = errno;
        destroy_raw(device, create.handle, create.obj_addr);
        throw_ioctl("RKNPU mmap failed", error);
    }

    // Device buffers are not guaranteed to be zeroed when the driver recycles
    // pages. The NPU can read past the logical tensor payload (row/atom
    // alignment and kernel padding), so leave every allocation deterministic.
    std::memset(mapping, 0, static_cast<std::size_t>(create.size));

    // The driver may map device allocations as cacheable. Clear CPU cache
    // lines after zeroing so the NPU never observes stale data or writes its
    // results under a dirty host line. The vendor runtime also syncs with the
    // driver immediately after mapping.
    detail::RknpuMemSync sync{};
    sync.flags = detail::kMemSyncBoth;
    sync.obj_addr = create.obj_addr;
    sync.offset = 0;
    sync.size = bytes;
    if (::ioctl(device->fd, detail::kIoctlMemSync, &sync) < 0) {
        const int error = errno;
        destroy_raw(device, create.handle, create.obj_addr);
        throw_ioctl("RKNPU memory sync failed", error);
    }

    auto state = std::make_shared<BufferState>();
    state->device = device;
    state->handle = create.handle;
    state->obj_addr = create.obj_addr;
    state->dma_addr = create.dma_addr;
    state->size = create.size;
    state->user_size = bytes;
    state->mapping = mapping;
    return state;
}

}  // namespace

const char* to_string(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::InvalidArgument:
            return "invalid_argument";
        case ErrorCode::Unsupported:
            return "unsupported";
        case ErrorCode::DeviceNotFound:
            return "device_not_found";
        case ErrorCode::PermissionDenied:
            return "permission_denied";
        case ErrorCode::DeviceIo:
            return "device_io";
        case ErrorCode::OutOfMemory:
            return "out_of_memory";
        case ErrorCode::Timeout:
            return "timeout";
        case ErrorCode::Busy:
            return "busy";
        case ErrorCode::InvalidState:
            return "invalid_state";
        case ErrorCode::Internal:
            return "internal";
    }
    return "unknown";
}

Error::Error(ErrorCode code, const std::string& message)
    : std::runtime_error(std::string(to_string(code)) + ": " + message),
      code_(code) {}

namespace detail {

Buffer DeviceAccess::allocate(Device& device, std::size_t bytes, uint32_t flags) {
    if (!device.state_) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    return Buffer(allocate_buffer(device.state_, bytes, flags));
}

Buffer DeviceAccess::allocate(const std::shared_ptr<DeviceState>& device,
                              std::size_t bytes, uint32_t flags) {
    return Buffer(allocate_buffer(device, bytes, flags));
}

DeviceState::~DeviceState() {
    close();
}

void DeviceState::close() noexcept {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

BufferState::~BufferState() {
    destroy();
}

void BufferState::destroy() noexcept {
    if (mapping != nullptr) {
        ::munmap(mapping, static_cast<std::size_t>(size));
        mapping = nullptr;
    }
    if (device && handle != 0) {
        destroy_raw(device, handle, obj_addr);
        handle = 0;
    }
}

}  // namespace detail

Buffer::Buffer(std::shared_ptr<detail::BufferState> state)
    : state_(std::move(state)), size_(state_ ? state_->size : 0) {}

Buffer::Buffer(std::shared_ptr<detail::BufferState> state, std::size_t offset_bytes,
               std::size_t size_bytes)
    : state_(std::move(state)), offset_bytes_(offset_bytes), size_(size_bytes) {}

Buffer::~Buffer() = default;

bool Buffer::valid() const noexcept {
    return state_ != nullptr;
}

std::size_t Buffer::size_bytes() const noexcept {
    return state_ ? size_ : 0;
}

namespace {

// Cache maintenance belongs to the host access itself: a CPU write cleans the
// touched cache lines for the device, and a CPU read invalidates them first.
// Doing this here instead of syncing every retained buffer in Program::submit
// avoids re-cleaning/re-invalidating megabytes of weights and activations on
// every inference.
void sync_buffer_for_host(const std::shared_ptr<BufferState>& state,
                          std::uint32_t flags, const char* what) {
    if (!state || !state->device || state->device->fd < 0 || state->user_size == 0) {
        return;
    }
    detail::RknpuMemSync sync{};
    sync.flags = flags;
    sync.obj_addr = state->obj_addr;
    sync.offset = 0;
    sync.size = state->user_size;
    errno = 0;
    if (::ioctl(state->device->fd, detail::kIoctlMemSync, &sync) != 0) {
        throw_ioctl(std::string("RKNPU cache sync failed while syncing ") + what, errno);
    }
}

}  // namespace

void Buffer::write(const void* src, std::size_t bytes, std::size_t offset) const {
    if (src == nullptr && bytes != 0) {
        throw Error(ErrorCode::InvalidArgument, "buffer write source is null");
    }
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "buffer is not valid");
    }
    if (offset > size_ || bytes > size_ - offset) {
        throw Error(ErrorCode::InvalidArgument, "buffer access is out of range");
    }
    std::memcpy(static_cast<std::byte*>(state_->mapping) + offset_bytes_ + offset,
                src, bytes);
    sync_buffer_for_host(state_, detail::kMemSyncToDevice, "buffer write");
}

void Buffer::read(void* dst, std::size_t bytes, std::size_t offset) const {
    if (dst == nullptr && bytes != 0) {
        throw Error(ErrorCode::InvalidArgument, "buffer read destination is null");
    }
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "buffer is not valid");
    }
    if (offset > size_ || bytes > size_ - offset) {
        throw Error(ErrorCode::InvalidArgument, "buffer access is out of range");
    }
    sync_buffer_for_host(state_, detail::kMemSyncFromDevice, "buffer read");
    std::memcpy(dst, static_cast<const std::byte*>(state_->mapping) + offset_bytes_ + offset,
                bytes);
}

Tensor::Tensor(std::shared_ptr<detail::TensorState> state)
    : state_(std::move(state)) {}

Tensor::~Tensor() = default;

bool Tensor::valid() const noexcept {
    return state_ != nullptr;
}

const TensorInfo& Tensor::info() const {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    return state_->info;
}

const Buffer& Tensor::buffer() const {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    return state_->buffer;
}

std::size_t Tensor::offset_bytes() const noexcept {
    return state_ ? state_->offset_bytes : 0;
}

std::size_t Tensor::element_count() const {
    return info().shape.element_count();
}

std::size_t Tensor::bytes() const {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    return state_->byte_size;
}

TensorKind Tensor::kind() const {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    return state_->kind;
}

Device::Device(std::shared_ptr<detail::DeviceState> state)
    : state_(std::move(state)) {}

Device::~Device() = default;

Device Device::open() {
    return open(OpenOptions{});
}

Device Device::open(const std::string& node) {
    OpenOptions options;
    options.node = node;
    return open(options);
}

Device Device::open(const OpenOptions& options) {
    if (!options.node.empty()) {
        return Device(open_node(options.node, options.soc));
    }

    std::string first_error;
    bool saw_node = false;
    for (const char* pattern : {"/dev/dri/card*", "/dev/dri/renderD*"}) {
        glob_t matches{};
        const int glob_rc = ::glob(pattern, 0, nullptr, &matches);
        if (glob_rc == GLOB_NOMATCH) {
            ::globfree(&matches);
            continue;
        }
        if (glob_rc != 0) {
            ::globfree(&matches);
            throw Error(ErrorCode::DeviceIo, "cannot enumerate DRM nodes");
        }
        saw_node = true;
        for (std::size_t i = 0; i < matches.gl_pathc; ++i) {
            try {
                auto state = open_node(matches.gl_pathv[i], options.soc);
                ::globfree(&matches);
                return Device(std::move(state));
            } catch (const Error& error) {
                if (error.code() != ErrorCode::DeviceNotFound && first_error.empty()) {
                    first_error = error.what();
                }
            }
        }
        ::globfree(&matches);
    }
    if (!saw_node) {
        throw Error(ErrorCode::DeviceNotFound, "no /dev/dri card or render nodes were found");
    }
    if (!first_error.empty()) {
        throw Error(ErrorCode::DeviceIo,
                    "no usable rknpu DRM node was found (" + first_error + ")");
    }
    throw Error(ErrorCode::DeviceNotFound,
                "no DRM node reported the rknpu driver");
}

bool Device::valid() const noexcept {
    return state_ != nullptr && state_->fd >= 0;
}

const DeviceInfo& Device::info() const {
    if (!valid()) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    return state_->info;
}

Buffer Device::allocate(std::size_t bytes) {
    return Buffer(allocate_buffer(state_, bytes, 0));
}

Tensor Device::create_tensor(const Buffer& buffer, const TensorInfo& info,
                             std::size_t offset_bytes) {
    if (!state_ || state_->fd < 0) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidArgument, "tensor buffer is not valid");
    }
    const std::size_t element = dtype_size(info.dtype);
    if (offset_bytes % element != 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "tensor offset is not aligned to the element size");
    }
    const std::size_t byte_size = tensor_bytes(info);
    if (offset_bytes > buffer.size_bytes() ||
        byte_size > buffer.size_bytes() - offset_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "tensor view does not fit in its buffer");
    }

    auto state = std::make_shared<detail::TensorState>();
    state->info = info;
    state->buffer = buffer;
    state->offset_bytes = offset_bytes;
    state->byte_size = byte_size;
    return Tensor(std::move(state));
}

Tensor Device::create_tensor(const TensorInfo& info) {
    const Buffer buffer = allocate(tensor_bytes(info));
    return create_tensor(buffer, info, 0);
}

void Device::write(const Tensor& tensor, const void* src) {
    if (!tensor.valid()) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    if (tensor.kind() != TensorKind::Contiguous) {
        throw Error(ErrorCode::InvalidArgument,
                    "raw tensor write is not valid for feature tensors; use write_feature");
    }
    tensor.buffer().write(src, tensor.bytes(), tensor.offset_bytes());
}

void Device::read(const Tensor& tensor, void* dst) const {
    if (!tensor.valid()) {
        throw Error(ErrorCode::InvalidState, "tensor is not valid");
    }
    if (tensor.kind() != TensorKind::Contiguous) {
        throw Error(ErrorCode::InvalidArgument,
                    "raw tensor read is not valid for feature tensors; use read_feature");
    }
    tensor.buffer().read(dst, tensor.bytes(), tensor.offset_bytes());
}

namespace {

arch::Architecture& architecture_of_device(const std::shared_ptr<detail::DeviceState>& state) {
    if (!state || state->fd < 0 || !state->architecture) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    return *state->architecture;
}

}  // namespace

bool Device::supports_scaled_silu() const {
    return architecture_of_device(state_).supports_scaled_silu();
}

bool Device::supports_silu_direct_offset() const {
    return architecture_of_device(state_).supports_silu_direct_offset();
}

bool Device::supports_conv2d_add() const {
    return architecture_of_device(state_).supports_conv2d_add();
}

float Device::conv_silu_bias_shift() const {
    return architecture_of_device(state_).conv_silu_bias_shift();
}

bool Device::conv2d_requires_channel_tiling(
    uint32_t h, uint32_t w, uint32_t cin, uint32_t cout, uint32_t kernel,
    uint32_t stride, uint32_t pad_top, uint32_t pad_left,
    bool depthwise) const {
    arch::Conv2dJob job;
    job.h = h;
    job.w = w;
    job.cin = cin;
    job.cout = cout;
    job.kernel = kernel;
    job.stride = stride;
    job.pad_top = job.pad_bottom = pad_top;
    job.pad_left = job.pad_right = pad_left;
    job.depthwise = depthwise;
    job.input_layout = FeatureLayout::Aligned;
    return architecture_of_device(state_).conv2d_channel_plan(job).required;
}

bool Device::matmul_b_as_conv_weight_supported(uint32_t k, uint32_t n) const {
    return architecture_of_device(state_).matmul_b_as_conv_weight_supported(k, n);
}

bool Device::supports_feature_transpose_concat() const {
    return architecture_of_device(state_).supports_feature_transpose_concat();
}

bool Device::supports_int8_conv2d() const {
    return architecture_of_device(state_).supports_int8_conv2d();
}

std::vector<std::uint16_t> Device::pack_feature_nchw_fp32(
    const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
    FeatureLayout layout) const {
    return architecture_of_device(state_).pack_feature_nchw_fp32(src, c, h, w,
                                                                 layout);
}

std::vector<float> Device::unpack_feature_to_nchw_fp32(
    const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h, uint32_t w,
    FeatureLayout layout) const {
    return architecture_of_device(state_).unpack_feature_to_nchw_fp32(
        src, c, h, w, layout);
}

std::vector<std::uint16_t> Device::pack_compact_c3_nchw_fp16(
    const std::vector<float>& src, uint32_t h, uint32_t w) const {
    return architecture_of_device(state_).pack_compact_c3_nchw_fp16(src, h, w);
}

std::size_t Device::compact_c3_storage_bytes(uint32_t h,
                                             uint32_t w) const {
    return architecture_of_device(state_).compact_c3_storage_bytes(h, w);
}

std::vector<std::uint16_t> Device::pack_conv_weight_c3_fp16(
    const std::vector<float>& src, uint32_t n, uint32_t kernel) const {
    return architecture_of_device(state_).pack_conv_weight_c3_fp16(src, n,
                                                                    kernel);
}

std::vector<std::uint16_t> Device::pack_conv_weight_fp16(
    const std::vector<float>& src, uint32_t n, uint32_t c,
    uint32_t kernel) const {
    return architecture_of_device(state_).pack_conv_weight_fp16(src, n, c,
                                                                kernel);
}

std::vector<std::uint16_t> Device::pack_depthwise_weight_fp16(
    const std::vector<float>& src, uint32_t c, uint32_t kernel) const {
    return architecture_of_device(state_).pack_depthwise_weight_fp16(src, c,
                                                                     kernel);
}

std::vector<std::uint16_t> Device::pack_matmul_weight_fp16(
    const std::vector<float>& src, uint32_t k, uint32_t n) const {
    return architecture_of_device(state_).pack_matmul_weight_fp16(src, k, n);
}

std::size_t Device::matmul_b_storage_bytes(uint32_t n,
                                           uint32_t k) const {
    return architecture_of_device(state_).matmul_b_storage_bytes(n, k);
}

std::size_t Device::int8_feature_storage_bytes(uint32_t c, uint32_t h,
                                               uint32_t w) const {
    return architecture_of_device(state_).int8_feature_storage_bytes(c, h, w);
}

std::size_t Device::int32_feature_storage_bytes(uint32_t c, uint32_t h,
                                                uint32_t w) const {
    return architecture_of_device(state_).int32_feature_storage_bytes(c, h, w);
}

std::size_t Device::int8_conv_weight_storage_bytes(uint32_t n, uint32_t c,
                                                   uint32_t kernel) const {
    return architecture_of_device(state_).int8_conv_weight_storage_bytes(
        n, c, kernel);
}

std::vector<std::int8_t> Device::pack_int8_feature_nchw(
    const std::vector<std::int8_t>& src, uint32_t c, uint32_t h,
    uint32_t w) const {
    return architecture_of_device(state_).pack_int8_feature_nchw(src, c, h, w);
}

std::vector<std::int8_t> Device::pack_conv_weight_int8(
    const std::vector<std::int8_t>& src, uint32_t n, uint32_t c,
    uint32_t kernel) const {
    return architecture_of_device(state_).pack_conv_weight_int8(src, n, c,
                                                                kernel);
}

std::vector<std::int32_t> Device::unpack_int32_feature_nchw(
    const Buffer& src, uint32_t c, uint32_t h, uint32_t w) const {
    if (!src.valid()) {
        throw Error(ErrorCode::InvalidState,
                    "INT32 feature source buffer is not valid");
    }
    const std::size_t bytes = int32_feature_storage_bytes(c, h, w);
    if (src.size_bytes() < bytes || bytes % sizeof(std::int32_t) != 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "INT32 feature source buffer is smaller than its logical tensor");
    }
    std::vector<std::int32_t> raw(bytes / sizeof(std::int32_t));
    src.read(raw.data(), bytes);
    return architecture_of_device(state_).unpack_int32_feature_nchw(raw, c, h, w);
}

namespace {

struct FeatureShape {
    uint32_t c = 0;
    uint32_t h = 0;
    uint32_t w = 0;
};

FeatureShape feature_shape(const Tensor& tensor, const char* role) {
    if (!tensor.valid()) {
        throw Error(ErrorCode::InvalidState,
                    std::string(role) + " tensor is not valid");
    }
    if (tensor.kind() != TensorKind::Feature) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) +
                        " must be a feature tensor created by create_feature_tensor");
    }
    if (tensor.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) + " feature tensor must be FP16");
    }
    const auto& dims = tensor.info().shape.dims();
    if (dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string(role) + " feature tensor shape must be [C][H][W]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        std::string(role) + " feature dimension is out of range");
        }
    }
    return FeatureShape{static_cast<uint32_t>(dims[0]),
                        static_cast<uint32_t>(dims[1]),
                        static_cast<uint32_t>(dims[2])};
}

}  // namespace

Tensor Device::reshape_feature(const Tensor& feature, const Shape& shape) {
    if (!state_ || state_->fd < 0) {
        throw Error(ErrorCode::InvalidState, "device is not open");
    }
    if (!feature.valid()) {
        throw Error(ErrorCode::InvalidState, "feature tensor is not valid");
    }
    if (feature.kind() != TensorKind::Feature ||
        feature.info().dtype != DType::Float16) {
        throw Error(ErrorCode::InvalidArgument,
                    "reshape_feature requires an FP16 Feature tensor");
    }
    const auto& old_dims = feature.info().shape.dims();
    const auto& new_dims = shape.dims();
    if (old_dims.size() != 3 || new_dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    "reshape_feature shapes must be [C][H][W]");
    }
    for (int64_t d : new_dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                         std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "reshape_feature dimension is out of range");
        }
    }
    const std::uint64_t old_c = static_cast<std::uint64_t>(old_dims[0]);
    const std::uint64_t old_t =
        static_cast<std::uint64_t>(old_dims[1]) * old_dims[2];
    const std::uint64_t new_c = static_cast<std::uint64_t>(new_dims[0]);
    const std::uint64_t new_t =
        static_cast<std::uint64_t>(new_dims[1]) * new_dims[2];
    if (new_c != old_c || new_t != old_t) {
        throw Error(ErrorCode::InvalidArgument,
                    "reshape_feature must preserve C and H*W");
    }
    const std::size_t bytes = architecture_of_device(state_).feature_storage_bytes(
        static_cast<std::uint32_t>(new_c), static_cast<std::uint32_t>(new_dims[1]),
        static_cast<std::uint32_t>(new_dims[2]), FeatureLayout::Aligned);
    if (bytes != feature.bytes()) {
        throw Error(ErrorCode::Unsupported,
                    "reshape_feature physical storage size differs");
    }
    auto view = std::make_shared<detail::TensorState>();
    view->info = TensorInfo{shape, DType::Float16};
    view->buffer = feature.buffer();
    view->offset_bytes = feature.offset_bytes();
    view->byte_size = bytes;
    view->kind = TensorKind::Feature;
    return Tensor(std::move(view));
}

Tensor Device::create_feature_tensor(const Shape& shape) {
    arch::Architecture& architecture = architecture_of_device(state_);
    const auto& dims = shape.dims();
    if (dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature tensor shape must be [C][H][W]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "feature dimension is out of range");
        }
    }
    const auto c = static_cast<uint32_t>(dims[0]);
    const auto h = static_cast<uint32_t>(dims[1]);
    const auto w = static_cast<uint32_t>(dims[2]);
    const std::size_t logical_bytes =
        architecture.feature_storage_bytes(c, h, w, FeatureLayout::Aligned);
    // Convolution writes whole channel atoms (16 for dense, 32 for
    // depthwise), which can run past the logical channel count (for example
    // depthwise C=80 writes a padded 96-channel tile).  Reserve tail space for
    // the largest atom while keeping the tensor's logical size unchanged.
    const std::uint32_t padded_c =
        c > 0xffffffffu - 31u ? c : ((c + 31u) & ~31u);
    const std::size_t physical_bytes =
        architecture.feature_storage_bytes(padded_c, h, w, FeatureLayout::Aligned);
    Buffer buffer = allocate(physical_bytes);
    auto tensor_state = std::make_shared<detail::TensorState>();
    tensor_state->info = TensorInfo{shape, DType::Float16};
    tensor_state->buffer = buffer;
    tensor_state->offset_bytes = 0;
    tensor_state->byte_size = logical_bytes;
    tensor_state->kind = TensorKind::Feature;
    return Tensor(std::move(tensor_state));
}

Tensor Device::create_feature_view(const Buffer& buffer, const Shape& shape,
                                   std::size_t offset_bytes) const {
    arch::Architecture& architecture = architecture_of_device(state_);
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidArgument, "feature view buffer is not valid");
    }
    const auto& dims = shape.dims();
    if (dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature tensor shape must be [C][H][W]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "feature dimension is out of range");
        }
    }
    const auto c = static_cast<uint32_t>(dims[0]);
    const auto h = static_cast<uint32_t>(dims[1]);
    const auto w = static_cast<uint32_t>(dims[2]);
    const std::size_t physical_bytes =
        architecture.feature_storage_bytes(c, h, w, FeatureLayout::Aligned);
    const std::size_t base = buffer.offset_bytes_;
    if (offset_bytes > buffer.size_bytes() ||
        (base + offset_bytes) % 16u != 0 ||
        physical_bytes > buffer.size_bytes() - offset_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature view does not fit the buffer or is not 16-byte aligned");
    }
    Buffer view(buffer.state_, base + offset_bytes, physical_bytes);
    auto tensor_state = std::make_shared<detail::TensorState>();
    tensor_state->info = TensorInfo{shape, DType::Float16};
    tensor_state->buffer = view;
    tensor_state->offset_bytes = 0;
    tensor_state->byte_size = physical_bytes;
    tensor_state->kind = TensorKind::Feature;
    return Tensor(std::move(tensor_state));
}


Tensor Device::create_feature_channel_view(const Buffer& buffer,
                                           const Shape& shape,
                                           uint32_t channel_offset) const {
    arch::Architecture& architecture = architecture_of_device(state_);
    const auto& dims = shape.dims();
    if (dims.size() != 3) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature tensor shape must be [C][H][W]");
    }
    for (int64_t d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) >
                          std::numeric_limits<uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "feature dimension is out of range");
        }
    }
    const auto h = static_cast<uint32_t>(dims[1]);
    const auto w = static_cast<uint32_t>(dims[2]);
    const std::uint32_t atom = architecture.feature_channel_atom();
    if (atom == 0) {
        throw Error(ErrorCode::Unsupported,
                    "feature channel views are not supported for this SoC");
    }
    if (channel_offset % atom != 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature channel view offset is not aligned to the channel atom");
    }
    const std::size_t offset_bytes =
        channel_offset == 0
            ? 0
            : architecture.feature_storage_bytes(channel_offset, h, w,
                                                 FeatureLayout::Aligned);
    return create_feature_view(buffer, shape, offset_bytes);
}

void Device::write_feature(const Tensor& tensor,
                           const std::vector<float>& nchw) {
    arch::Architecture& architecture = architecture_of_device(state_);
    const FeatureShape shape = feature_shape(tensor, "write_feature");
    const std::uint64_t expected =
        static_cast<std::uint64_t>(shape.c) * shape.h * shape.w;
    if (nchw.size() != expected) {
        throw Error(ErrorCode::InvalidArgument,
                    "feature host data size does not match C*H*W");
    }
    const std::vector<std::uint16_t> packed =
        architecture.pack_feature_nchw_fp32(nchw, shape.c, shape.h, shape.w,
                                             FeatureLayout::Aligned);
    if (packed.size() * sizeof(std::uint16_t) != tensor.bytes()) {
        throw Error(ErrorCode::InvalidState,
                    "feature tensor storage does not match the architecture layout");
    }
    tensor.buffer().write(packed.data(), tensor.bytes(), tensor.offset_bytes());
}

std::vector<float> Device::read_feature(const Tensor& tensor) const {
    arch::Architecture& architecture = architecture_of_device(state_);
    const FeatureShape shape = feature_shape(tensor, "read_feature");
    if (tensor.bytes() % sizeof(std::uint16_t) != 0) {
        throw Error(ErrorCode::InvalidState,
                    "feature tensor storage is not FP16-sized");
    }
    std::vector<std::uint16_t> packed(
        tensor.bytes() / sizeof(std::uint16_t), 0);
    tensor.buffer().read(packed.data(), tensor.bytes(), tensor.offset_bytes());
    return architecture.unpack_feature_to_nchw_fp32(
        packed, shape.c, shape.h, shape.w, FeatureLayout::Aligned);
}

}  // namespace rknpu
