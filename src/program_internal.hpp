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
    // Non-zero when the task belongs to a group of mutually independent
    // tasks (for example the M tiles of one MatMul on RK3588). A parallel
    // group may be spread over several NPU cores; every other task stays on
    // the serial core-0 chain. Groups are separated by submission barriers.
    std::uint32_t parallel_group = 0;
    // Set by a backend for a task that leaves the core needing a reset after
    // a successful synchronous submission. The RK3566 PPU is the current
    // example: a job ending in a PPU task wedges the next job unless the core
    // is reset first. Only the final task's flag is acted on.
    bool reset_after_submit = false;
    // Relative resource estimate used only to balance independent chains in a
    // parallel batch.  Encoders that can estimate work (currently Conv) set
    // it; unset tasks force count-based balancing for the whole merged slice.
    double cost = 0.0;
};

struct TaskBatchLane {
    std::size_t begin = 0;
    std::size_t end = 0;
};

struct TaskBatch {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::vector<TaskBatchLane> lanes;
};

struct CoreRange {
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

struct JobSlice {
    std::vector<std::size_t> order;  // indices into ProgramState::tasks
    std::vector<CoreRange> ranges;   // one entry per used core
    std::uint32_t core_mask = 1;
    // Precomputed chain-tail markers used while building the PC tail words.
    std::vector<std::uint8_t> range_last;
};

struct SliceLayout {
    std::vector<std::uint64_t> chunk_offsets;
    std::uint64_t command_bytes = 0;
};

struct ProgramState {
    std::shared_ptr<DeviceState> device;
    std::vector<RawTask> tasks;
    std::vector<Buffer> retained;
    // Job-level submit flags; LUT/fused-graph programs use PC-only (0x1),
    // standalone operator programs use PC+ping-pong (0x5).
    std::uint32_t job_flags = 0x5;
    // Last LUT table loaded on core 0 by the current serial slice. Cleared
    // whenever a parallel task is appended because a later slice may run on
    // different cores or after another context has changed the LUT.
    const void* core0_lut = nullptr;

    // Cached submission buffers. The command stream is immutable once built,
    // so repeated submits of the same Program can reuse it without another
    // allocation, memset and cache clean. Task descriptors are rewritten on
    // every submit because the driver may update their status fields.
    std::uint64_t generation = 0;       // bumped by append/clear/core-limit
    std::uint64_t cached_generation = ~std::uint64_t{0};
    // The task list and its parallel groups are immutable once lowering
    // finishes, so repeated submits reuse the slice plan and layouts.
    std::uint64_t cached_plan_generation = ~std::uint64_t{0};
    std::vector<JobSlice> cached_plan;
    std::vector<SliceLayout> cached_plan_layouts;
    struct CachedSlice {
        Buffer commands;
        Buffer descriptors;
        std::size_t command_bytes = 0;
        std::size_t task_count = 0;
    };
    std::vector<CachedSlice> cached_slices;

    // Group id currently assigned by ProgramAccess::append to parallel tasks.
    std::uint32_t active_parallel_group = 0;
    std::uint32_t next_parallel_group = 0;
    // Upper bound on NPU cores used for parallel groups; 0 means the
    // architecture's core count. Setting 1 disables multi-core dispatch.
    std::uint32_t core_limit = 0;
    // Small retained scratch area used as the DPU/RDMA dummy destination by
    // the per-core LUT loader tasks of parallel convolutions.
    Buffer lut_scratch;

    // Completed parallel batches in append order. Each batch covers a
    // contiguous task range made of independent lanes; submit() merges the
    // corresponding slices of all lanes into one slice.
    std::vector<TaskBatch> batches;
    bool batch_open = false;
    bool lane_open = false;
    std::size_t open_lane_begin = 0;
    TaskBatch open_batch;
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
        ProgramState& program_state = state(program);
        if (task.parallel_group == 0) {
            task.parallel_group = program_state.active_parallel_group;
        }
        if (task.parallel_group != 0) {
            program_state.core0_lut = nullptr;
        }
        program_state.tasks.push_back(std::move(task));
        program_state.generation++;
    }

    static void retain(Program& program, const Buffer& buffer) {
        if (buffer.valid()) {
            state(program).retained.push_back(buffer);
        }
    }

    // A parallel group immediately after a PPU task would make the preceding
    // serial slice end in that PPU. The driver requires a cleanup reset after
    // a slice whose final task is a PPU, which costs about 100 ms. Keep the
    // next operator serial in that case and let a later operator parallelize.
    static bool can_begin_parallel(Program& program);
    // True while a parallel batch or an operator parallel group is open; a
    // library encoder must not start its own batch in that state.
    static bool batch_or_group_open(Program& program) {
        const ProgramState& program_state = state(program);
        return program_state.batch_open ||
               program_state.active_parallel_group != 0u;
    }
    // Return the 32-bit DMA address of a lazily allocated scratch buffer with
    // at least slots*slot_bytes bytes. Kept on ProgramState so the buffer
    // lives as long as the Program.
    static std::uint64_t lut_scratch_address(Program& program,
                                            std::uint32_t slots,
                                            std::uint32_t slot_bytes);

    // Mark every task appended until the matching end_parallel() as a member
    // of one independent group. The caller must guarantee the tasks write
    // disjoint data and do not read each other's output.
    static std::uint32_t begin_parallel(Program& program) {
        ProgramState& program_state = state(program);
        if (!can_begin_parallel(program)) {
            program_state.active_parallel_group = 0;
            return 0;
        }
        const std::uint32_t id = ++program_state.next_parallel_group;
        if (id == 0) {
            throw Error(ErrorCode::InvalidState,
                        "parallel task group id wrapped around");
        }
        program_state.active_parallel_group = id;
        return id;
    }

    static void end_parallel(Program& program) {
        state(program).active_parallel_group = 0;
    }
};

// RAII helper used by an operator encoder to enclose its independent tasks.
class ParallelScope {
public:
    explicit ParallelScope(Program& program) : program_(&program) {
        ProgramAccess::begin_parallel(program);
    }
    ~ParallelScope() {
        if (program_ != nullptr) {
            ProgramAccess::end_parallel(*program_);
        }
    }
    ParallelScope(const ParallelScope&) = delete;
    ParallelScope& operator=(const ParallelScope&) = delete;

private:
    Program* program_ = nullptr;
};

}  // namespace rknpu::detail
