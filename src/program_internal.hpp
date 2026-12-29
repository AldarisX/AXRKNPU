// program_internal.hpp - state and append hooks used by the operator encoders
#pragma once

#include "rknpu/program.hpp"

#include "state.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace rknpu::detail {

struct RawTask {
    std::vector<std::uint64_t> body;
    std::uint32_t flags = 0;
    std::uint32_t op_idx = 0;
    std::uint32_t enable_mask = 0x0f;
    std::uint32_t int_mask = 0x300;
    std::uint32_t int_clear = 0x1ffff;
    std::uint32_t op_enable = 0x0f;
    // Set by a backend for a task that leaves the core needing a reset after
    // a successful synchronous submission. The RK3566 PPU is the current
    // example: a job ending in a PPU task wedges the next job unless the core
    // is reset first. Only the final task's flag is acted on.
    bool reset_after_submit = false;
};

struct ProgramState {
    std::shared_ptr<DeviceState> device;
    std::vector<RawTask> tasks;
    std::vector<Buffer> retained;
    // Job-level submit flags; LUT/fused-graph programs use PC-only (0x1),
    // standalone operator programs use PC+ping-pong (0x5).
    std::uint32_t job_flags = 0x5;

    // Cached submission buffers. The command stream is immutable once built,
    // so repeated submits of the same Program can reuse it without another
    // allocation, memset and cache clean. Task descriptors are rewritten on
    // every submit because the driver may update their status fields.
    std::uint64_t generation = 0;       // bumped by append/clear
    std::uint64_t cached_generation = ~std::uint64_t{0};
    std::size_t cached_command_bytes = 0;
    std::size_t cached_task_count = 0;
    Buffer cached_commands;
    Buffer cached_descriptors;
};

struct ProgramAccess {
    static ProgramState& state(Program& program) {
        if (!program.state_) {
            throw Error(ErrorCode::InvalidState, "program is not valid");
        }
        return *program.state_;
    }

    static std::shared_ptr<ProgramState> shared_state(Program& program) {
        return program.state_;
    }

    static void append(Program& program, RawTask task) {
        if (task.body.empty()) {
            throw Error(ErrorCode::InvalidArgument, "a task must contain at least one register command");
        }
        ProgramState& st = state(program);
        st.tasks.push_back(std::move(task));
        st.generation++;
    }

    static void retain(Program& program, const Buffer& buffer) {
        if (buffer.valid()) {
            state(program).retained.push_back(buffer);
        }
    }
};

}  // namespace rknpu::detail
