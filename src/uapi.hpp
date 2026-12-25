// uapi.hpp - private RKNPU DRM ABI definitions
#pragma once

#include <cstdint>
#include <sys/ioctl.h>

namespace rknpu::detail {

// The driver uses packed DRM ioctl payloads. These are ABI definitions, not
// implementation details copied from a client library.
#pragma pack(push, 1)
struct RknpuAction {
    uint32_t flags;
    uint32_t value;
};

struct RknpuMemCreate {
    uint32_t handle;
    uint32_t flags;
    uint64_t size;
    uint64_t obj_addr;
    uint64_t dma_addr;
    uint64_t sram_size;
    int32_t iommu_domain_id;
    uint32_t core_mask;
};

struct RknpuMemMap {
    uint32_t handle;
    uint32_t reserved;
    uint64_t offset;
};

struct RknpuMemDestroy {
    uint32_t handle;
    uint32_t reserved;
    uint64_t obj_addr;
};

struct RknpuMemSync {
    uint32_t flags;
    uint32_t reserved;
    uint64_t obj_addr;
    uint64_t offset;
    uint64_t size;
};

struct RknpuSubcoreTask {
    uint32_t task_start;
    uint32_t task_number;
};

struct RknpuSubmit {
    uint32_t flags;
    uint32_t timeout;
    uint32_t task_start;
    uint32_t task_number;
    uint32_t task_counter;
    int32_t priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id;
    uint32_t reserved;
    uint64_t task_base_addr;
    int64_t hw_elapse_time;
    uint32_t core_mask;
    int32_t fence_fd;
    RknpuSubcoreTask subcore_task[5];
};

struct RknpuTask {
    uint32_t flags;
    uint32_t op_idx;
    uint32_t enable_mask;
    uint32_t int_mask;
    uint32_t int_clear;
    uint32_t int_status;
    uint32_t regcfg_amount;
    uint32_t regcfg_offset;
    uint64_t regcmd_addr;
};
#pragma pack(pop)

static_assert(sizeof(RknpuAction) == 8, "RKNPU action ABI");
static_assert(sizeof(RknpuMemCreate) == 48, "RKNPU mem-create ABI");
static_assert(sizeof(RknpuMemMap) == 16, "RKNPU mem-map ABI");
static_assert(sizeof(RknpuMemDestroy) == 16, "RKNPU mem-destroy ABI");
static_assert(sizeof(RknpuMemSync) == 32, "RKNPU mem-sync ABI");
static_assert(sizeof(RknpuSubmit) == 104, "RKNPU submit ABI");
static_assert(sizeof(RknpuTask) == 40, "RKNPU task ABI");

// DRM ioctl numbers use the standard _IOC bit layout. The ioctl is addressed
// to DRM major 'd'; command numbers 0x40..0x45 are the RKNPU extension.
template <typename T>
constexpr unsigned long iowr(unsigned nr) {
    return (3ul << 30) | (static_cast<unsigned long>(sizeof(T)) << 16) |
           (static_cast<unsigned long>('d') << 8) | nr;
}

template <typename T>
constexpr unsigned long iow(unsigned nr) {
    return (1ul << 30) | (static_cast<unsigned long>(sizeof(T)) << 16) |
           (static_cast<unsigned long>('d') << 8) | nr;
}

constexpr unsigned long kIoctlAction = iowr<RknpuAction>(0x40);
constexpr unsigned long kIoctlSubmit = iowr<RknpuSubmit>(0x41);
constexpr unsigned long kIoctlMemCreate = iowr<RknpuMemCreate>(0x42);
constexpr unsigned long kIoctlMemMap = iowr<RknpuMemMap>(0x43);
constexpr unsigned long kIoctlMemDestroy = iowr<RknpuMemDestroy>(0x44);
constexpr unsigned long kIoctlMemSync = iowr<RknpuMemSync>(0x45);

constexpr uint32_t kActionGetDriverVersion = 1;
constexpr uint32_t kActionReset = 6;
constexpr uint32_t kActionGetIommuEnabled = 18;

constexpr uint32_t kJobPc = 1u << 0;
constexpr uint32_t kJobPingPong = 1u << 2;

constexpr uint32_t kMemNonContiguous = 0x1;
constexpr uint32_t kMemCacheable = 0x2;
constexpr uint32_t kMemWriteCombine = 0x4;
constexpr uint32_t kMemKernelMapping = 0x8;
constexpr uint32_t kMemSyncToDevice = 0x1;
constexpr uint32_t kMemSyncFromDevice = 0x2;
constexpr uint32_t kMemSyncBoth = 0x3;

}  // namespace rknpu::detail
