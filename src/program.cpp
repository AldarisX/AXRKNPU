#include "rknpu/program.hpp"

#include "access.hpp"
#include "arch/machine.hpp"
#include "program_internal.hpp"
#include "registers.hpp"
#include "uapi.hpp"

#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <sys/ioctl.h>
#include <vector>

namespace rknpu {

namespace {

using detail::ProgramState;
using detail::RawTask;

constexpr std::size_t kPcTailWords = 4;
constexpr std::uint32_t kSubmitTimeoutMs = 6000;

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

void reset_device(const std::shared_ptr<detail::DeviceState>& device) noexcept {
    if (!device || device->fd < 0) {
        return;
    }
    detail::RknpuAction action{};
    action.flags = detail::kActionReset;
    (void)::ioctl(device->fd, detail::kIoctlAction, &action);
}

std::size_t task_word_size(const RawTask& task) {
    return task.body.size() + kPcTailWords;
}

}  // namespace

Program::Program(Device device) {
    if (!device.valid()) {
        throw Error(ErrorCode::InvalidState, "cannot create a program without an open device");
    }
    auto state = std::make_shared<ProgramState>();
    state->device = detail::DeviceAccess::state(device);
    state_ = std::move(state);
}

Program::Program(std::shared_ptr<ProgramState> state) : state_(std::move(state)) {}

Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

bool Program::empty() const noexcept {
    return !state_ || state_->tasks.empty();
}

void Program::clear() {
    if (state_) {
        state_->tasks.clear();
        state_->retained.clear();
        state_->generation++;
    }
}

void Program::submit() {
    if (!state_ || !state_->device || state_->device->fd < 0) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    if (state_->tasks.empty()) {
        throw Error(ErrorCode::InvalidState, "cannot submit an empty program");
    }

    const auto& device = state_->device;
    if (device->ioctl_failed) {
        throw Error(ErrorCode::InvalidState,
                    "device context is unusable after a failed submission: " +
                        device->failure_reason + "; open a new Device to continue");
    }
    if (!device->architecture) {
        throw Error(ErrorCode::InvalidState, "device has no architecture backend");
    }
    const arch::PcChainSpec& pc = device->architecture->pc_chain();
    if (pc.amount_scale == 0 || pc.chunk_alignment == 0) {
        throw Error(ErrorCode::Unsupported,
                    "architecture command-chain parameters are invalid");
    }
    std::vector<std::uint64_t> chunk_offsets(state_->tasks.size());
    std::uint64_t command_bytes = 0;
    for (std::size_t i = 0; i < state_->tasks.size(); ++i) {
        chunk_offsets[i] = command_bytes;
        command_bytes += align_up(task_word_size(state_->tasks[i]) * sizeof(std::uint64_t),
                                  pc.chunk_alignment);
    }
    if (command_bytes == 0 ||
        command_bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "program command stream is too large");
    }

    const std::size_t task_bytes =
        state_->tasks.size() * sizeof(detail::RknpuTask);
    Buffer commands;
    Buffer task_descriptors;
    const bool reuse_commands =
        state_->cached_commands.valid() && state_->cached_descriptors.valid() &&
        state_->cached_generation == state_->generation &&
        state_->cached_command_bytes == command_bytes &&
        state_->cached_task_count == state_->tasks.size();
    if (reuse_commands) {
        commands = state_->cached_commands;
        task_descriptors = state_->cached_descriptors;
    } else {
        commands = detail::DeviceAccess::allocate(device, command_bytes, 0);
        task_descriptors = detail::DeviceAccess::allocate(device, task_bytes,
                                                          detail::kMemKernelMapping);
        state_->cached_commands = commands;
        state_->cached_descriptors = task_descriptors;
        state_->cached_generation = state_->generation;
        state_->cached_command_bytes = command_bytes;
        state_->cached_task_count = state_->tasks.size();
    }

    const std::uint64_t command_dma = detail::BufferAccess::dma_address(commands);
    const std::uint64_t task_dma = detail::BufferAccess::dma_address(task_descriptors);
    if (command_dma + command_bytes > (std::uint64_t{1} << 32) ||
        task_dma > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "submission buffers do not fit the 32-bit command window");
    }

    // On a cache hit the command stream is already on the device; only rebuild
    // the task descriptors (the driver may update their status fields).
    std::vector<std::uint64_t> command_words;
    if (!reuse_commands)
        command_words.assign(command_bytes / sizeof(std::uint64_t), 0);
    std::vector<detail::RknpuTask> descriptors(state_->tasks.size());
    for (std::size_t i = 0; i < state_->tasks.size(); ++i) {
        const RawTask& task = state_->tasks[i];
        if (!reuse_commands) {
            const std::size_t word_offset = chunk_offsets[i] / sizeof(std::uint64_t);
            std::memcpy(command_words.data() + word_offset, task.body.data(),
                        task.body.size() * sizeof(std::uint64_t));

            std::uint64_t* tail =
                command_words.data() + word_offset + task.body.size();
            if (i + 1 < state_->tasks.size()) {
                const std::uint64_t next_address =
                    command_dma + chunk_offsets[i + 1];
                const std::uint64_t next_body_words = state_->tasks[i + 1].body.size();
                const std::uint64_t next_amount =
                    (next_body_words + kPcTailWords + pc.amount_scale - 1) /
                        pc.amount_scale -
                    1;
                tail[0] = detail::encode_register(
                    pc.target_pc_reg, pc.reg_pc_base_address,
                    static_cast<std::uint32_t>(next_address & 0xfffffff0ull));
                tail[1] = detail::encode_register(
                    pc.target_pc_reg, pc.reg_pc_register_amounts,
                    static_cast<std::uint32_t>(next_amount));
            } else {
                tail[0] = detail::encode_register(pc.target_nop, 0, 0);
                tail[1] = detail::encode_register(
                    pc.target_pc_reg, pc.reg_pc_register_amounts, 0);
            }
            tail[2] = detail::encode_register(pc.target_version, 0, 0);
            tail[3] = detail::encode_register(pc.target_pc,
                                              pc.reg_operation_enable,
                                              task.op_enable);
        }

        detail::RknpuTask& descriptor = descriptors[i];
        descriptor.flags = task.flags;
        descriptor.op_idx = task.op_idx;
        descriptor.enable_mask = task.enable_mask;
        descriptor.int_mask = task.int_mask;
        descriptor.int_clear = task.int_clear;
        descriptor.int_status = 0;
        descriptor.regcfg_amount = static_cast<std::uint32_t>(task.body.size());
        descriptor.regcfg_offset = 0;
        descriptor.regcmd_addr = command_dma + chunk_offsets[i];
    }

    if (!reuse_commands) {
        commands.write(command_words.data(),
                       command_words.size() * sizeof(std::uint64_t));
    }
    task_descriptors.write(descriptors.data(),
                           descriptors.size() * sizeof(detail::RknpuTask));

    // Command streams and task descriptors were just written through
    // Buffer::write(), which cleans their cache lines for the device. Retained
    // operator buffers are likewise synced by their Buffer::write/read calls,
    // so there is no per-submit sweep over all weights and activations.

    detail::RknpuSubmit submit{};
    submit.flags = state_->job_flags;
    submit.timeout = kSubmitTimeoutMs;
    submit.task_number = static_cast<std::uint32_t>(state_->tasks.size());
    submit.task_counter = submit.task_number;
    submit.priority = 1;
    submit.task_obj_addr = detail::BufferAccess::object_address(task_descriptors);
    submit.iommu_domain_id = 0;
    submit.task_base_addr = 0;
    submit.fence_fd = -1;
    submit.core_mask = device->architecture->profile().default_core_mask;

    errno = 0;
    if (::ioctl(device->fd, detail::kIoctlSubmit, &submit) != 0) {
        const int error = errno;
        device->ioctl_failed = true;
        device->failure_reason =
            "submit failed: " + std::string(std::strerror(error));
        reset_device(device);
        const ErrorCode code =
            (error == ETIMEDOUT) ? ErrorCode::Timeout : ErrorCode::DeviceIo;
        throw Error(code, "RKNPU submit failed: " + std::string(std::strerror(error)));
    }

    // A job whose final task is the RK3566 PPU leaves the core in a state
    // that makes the next job hang until the core is reset. This is harmless
    // when a non-PPU task follows the PPU in the same job, but a standalone
    // pooling program needs an explicit reset after the submit completes.
    if (state_->tasks.back().reset_after_submit) {
        detail::RknpuAction action{};
        action.flags = detail::kActionReset;
        errno = 0;
        if (::ioctl(device->fd, detail::kIoctlAction, &action) != 0) {
            const int error = errno;
            device->ioctl_failed = true;
            device->failure_reason =
                "post-submit cleanup reset failed: " +
                std::string(std::strerror(error));
            throw Error(ErrorCode::DeviceIo,
                        "RKNPU cleanup reset failed: " +
                            std::string(std::strerror(error)));
        }
    }
}

}  // namespace rknpu
