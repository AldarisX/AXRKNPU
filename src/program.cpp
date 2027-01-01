#include "rknpu/program.hpp"

#include "access.hpp"
#include "arch/machine.hpp"
#include "program_internal.hpp"
#include "registers.hpp"
#include "uapi.hpp"

#include <algorithm>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <sys/ioctl.h>
#include <vector>

namespace rknpu {

namespace {

using detail::CoreRange;
using detail::JobSlice;
using detail::ProgramState;
using detail::SliceLayout;
using detail::TaskBatch;
using detail::TaskBatchLane;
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

namespace detail {

bool ProgramAccess::can_begin_parallel(Program& program) {
    const ProgramState& program_state = state(program);
    return program_state.tasks.empty() ||
           !program_state.tasks.back().reset_after_submit;
}

std::uint64_t ProgramAccess::lut_scratch_address(Program& program,
                                                 std::uint32_t slots,
                                                 std::uint32_t slot_bytes) {
    if (slots == 0 || slot_bytes == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "LUT scratch slot dimensions must be non-zero");
    }
    ProgramState& program_state = state(program);
    const std::uint64_t need =
        static_cast<std::uint64_t>(slots) * slot_bytes;
    if (need > (std::uint64_t{1} << 32)) {
        throw Error(ErrorCode::Unsupported,
                    "LUT scratch buffer exceeds the 32-bit window");
    }
    if (!program_state.lut_scratch.valid()) {
        if (!program_state.device) {
            throw Error(ErrorCode::InvalidState,
                        "program has no device for LUT scratch allocation");
        }
        // Device allocations are page-rounded; allocate at least a page so
        // all current and future per-core slots share one stable address.
        const std::size_t bytes = static_cast<std::size_t>(
            std::max<std::uint64_t>(need, 4096u));
        program_state.lut_scratch =
            DeviceAccess::allocate(program_state.device, bytes, 0);
    }
    if (program_state.lut_scratch.size_bytes() < need) {
        throw Error(ErrorCode::Unsupported,
                    "LUT scratch buffer is smaller than the requested slots");
    }
    const std::uint64_t address =
        BufferAccess::dma_address(program_state.lut_scratch);
    if (address == 0 || address > (std::uint64_t{1} << 32) - need) {
        throw Error(ErrorCode::Unsupported,
                    "LUT scratch buffer is outside the 32-bit command window");
    }
    return address;
}

}  // namespace detail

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
        state_->core0_lut = nullptr;
        state_->batches.clear();
        state_->batch_open = false;
        state_->lane_open = false;
        state_->open_batch = TaskBatch{};
        state_->generation++;
    }
}

void Program::begin_parallel_batch() {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    ProgramState& st = *state_;
    if (st.batch_open) {
        throw Error(ErrorCode::InvalidState,
                    "a parallel batch is already open");
    }
    if (st.active_parallel_group != 0) {
        throw Error(ErrorCode::InvalidState,
                    "a parallel batch cannot start inside a parallel group");
    }
    st.batch_open = true;
    st.lane_open = false;
    st.open_batch = TaskBatch{};
    st.open_batch.begin = st.tasks.size();
}

void Program::begin_batch_lane() {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    ProgramState& st = *state_;
    if (!st.batch_open) {
        throw Error(ErrorCode::InvalidState,
                    "begin_batch_lane requires an open parallel batch");
    }
    if (st.lane_open) {
        throw Error(ErrorCode::InvalidState,
                    "a batch lane is already open");
    }
    if (st.active_parallel_group != 0) {
        throw Error(ErrorCode::InvalidState,
                    "a batch lane cannot start inside a parallel group");
    }
    st.lane_open = true;
    st.open_lane_begin = st.tasks.size();
    // Each lane is an independent scheduling chain and may end up on a
    // different core in a merged slice. Forget the core-0 LUT state so the
    // lane's first serial LUT user reloads its table on whatever core runs it.
    st.core0_lut = nullptr;
}

void Program::end_batch_lane() {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    ProgramState& st = *state_;
    if (!st.lane_open) {
        throw Error(ErrorCode::InvalidState, "no batch lane is open");
    }
    if (st.active_parallel_group != 0) {
        throw Error(ErrorCode::InvalidState,
                    "a batch lane cannot end inside a parallel group");
    }
    st.open_batch.lanes.push_back(
        TaskBatchLane{st.open_lane_begin, st.tasks.size()});
    st.lane_open = false;
}

void Program::end_parallel_batch() {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    ProgramState& st = *state_;
    if (!st.batch_open) {
        throw Error(ErrorCode::InvalidState,
                    "end_parallel_batch without an open batch");
    }
    if (st.lane_open) {
        throw Error(ErrorCode::InvalidState,
                    "end_parallel_batch while a lane is still open");
    }
    st.batch_open = false;
    // The last lane may have run on a core other than core 0 (or on a core
    // that later merged chains changed); subsequent serial work must reload
    // its LUT instead of trusting the tracked core-0 table.
    st.core0_lut = nullptr;
    TaskBatch batch = std::move(st.open_batch);
    st.open_batch = TaskBatch{};
    batch.end = st.tasks.size();
    bool usable = batch.lanes.size() >= 2u;
    for (const TaskBatchLane& lane : batch.lanes) {
        if (lane.end <= lane.begin) usable = false;
    }
    if (usable) {
        st.batches.push_back(std::move(batch));
    }
}

void Program::set_core_limit(std::uint32_t cores) {
    if (!state_) {
        throw Error(ErrorCode::InvalidState, "program is not valid");
    }
    if (state_->core_limit != cores) {
        state_->core_limit = cores;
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
    if (state_->batch_open || state_->lane_open) {
        throw Error(ErrorCode::InvalidState,
                    "cannot submit while a parallel batch is open");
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
    const arch::MachineProfile& profile = device->architecture->profile();

    std::uint32_t max_cores = profile.cores ? profile.cores : 1u;
    if (state_->core_limit != 0) {
        max_cores = std::min(max_cores, std::max<std::uint32_t>(1u, state_->core_limit));
    }

    // Split the ordered task list into synchronous jobs. Consecutive tasks
    // without a parallel group form one serial job; a group of mutually
    // independent tasks may be spread over several cores. A parallel group
    // with fewer than two tasks is folded into the serial work. Every job is
    // separated by an ioctl barrier, so dependent operators stay ordered.
    const bool plan_cached =
        state_->cached_plan_generation == state_->generation &&
        !state_->cached_plan.empty();
    std::vector<JobSlice> built_slices;
    std::vector<SliceLayout> built_layouts;
    if (!plan_cached) {
        const std::size_t task_count = state_->tasks.size();
        if (max_cores <= 1) {
            JobSlice slice;
            slice.order.reserve(task_count);
            for (std::size_t i = 0; i < task_count; ++i) slice.order.push_back(i);
            slice.ranges.push_back(CoreRange{0, static_cast<std::uint32_t>(task_count)});
            slice.core_mask = profile.default_core_mask;
            built_slices.push_back(std::move(slice));
        } else {
            std::map<std::uint32_t, std::uint32_t> group_sizes;
            for (const RawTask& task : state_->tasks) {
                if (task.parallel_group != 0) ++group_sizes[task.parallel_group];
            }
            auto is_parallel = [&](std::size_t index) {
                const std::uint32_t group = state_->tasks[index].parallel_group;
                if (group == 0) return false;
                const auto it = group_sizes.find(group);
                return it != group_sizes.end() && it->second >= 2u;
            };
            auto build_range_slices = [&](std::size_t begin,
                                          std::size_t end) {
                std::vector<JobSlice> result;
                std::size_t i = begin;
                while (i < end) {
                    if (!is_parallel(i)) {
                        std::size_t j = i;
                        while (j < end && !is_parallel(j)) ++j;
                        JobSlice slice;
                        for (std::size_t k = i; k < j; ++k) slice.order.push_back(k);
                        slice.ranges.push_back(
                            CoreRange{0, static_cast<std::uint32_t>(j - i)});
                        slice.core_mask = profile.default_core_mask;
                        result.push_back(std::move(slice));
                        i = j;
                        continue;
                    }
                    const std::uint32_t group =
                        state_->tasks[i].parallel_group;
                    std::size_t j = i;
                    while (j < end &&
                           state_->tasks[j].parallel_group == group) {
                        ++j;
                    }
                    const std::size_t count = j - i;
                    const std::uint32_t cores = static_cast<std::uint32_t>(
                        std::min<std::size_t>(max_cores, count));
                    JobSlice slice;
                    slice.order.resize(count);
                    std::uint32_t position = 0;
                    for (std::uint32_t core = 0; core < cores; ++core) {
                        const std::uint32_t range_begin = position;
                        for (std::size_t t = core; t < count; t += cores) {
                            slice.order[position++] = i + t;
                        }
                        slice.ranges.push_back(
                            CoreRange{range_begin, position - range_begin});
                    }
                    slice.core_mask = (std::uint32_t{1} << cores) - 1u;
                    result.push_back(std::move(slice));
                    i = j;
                }
                return result;
            };

            // Merge the corresponding slices of independent lanes in one parallel
            // batch. Each core runs the first lane's chain for that slice, then
            // the second lane's chain, and so on; a single barrier ends the merged
            // slice. Lanes are only merged when their slice structure matches.
            auto append_batch = [&](const TaskBatch& batch) {
                std::vector<std::vector<JobSlice>> lanes;
                lanes.reserve(batch.lanes.size());
                for (const TaskBatchLane& lane : batch.lanes) {
                    if (lane.end <= lane.begin) return false;
                    lanes.push_back(build_range_slices(lane.begin, lane.end));
                    if (lanes.back().empty()) return false;
                }
                std::size_t max_slices = 0;
                for (const auto& lane_slices : lanes)
                    max_slices = std::max(max_slices, lane_slices.size());
                for (std::size_t k = 0; k < max_slices; ++k) {
                    std::vector<std::size_t> participants;
                    for (std::size_t l = 0; l < lanes.size(); ++l) {
                        if (k < lanes[l].size()) participants.push_back(l);
                    }
                    bool merge = participants.size() >= 2u;
                    // A PPU task at the end of a lane's slice needs the driver
                    // cleanup reset; keep such slices unmerged so every required
                    // reset still follows its slice.
                    for (std::size_t l : participants) {
                        if (state_->tasks[lanes[l][k].order.back()]
                                .reset_after_submit) {
                            merge = false;
                        }
                    }
                    if (!merge) {
                        for (std::size_t l : participants) {
                            built_slices.push_back(std::move(lanes[l][k]));
                        }
                        continue;
                    }
                    // Each lane slice is a set of per-core task chains.  Chains
                    // from independent lanes are themselves independent, so
                    // redistribute whole chains over the cores instead of
                    // concatenating lane 0's chain onto core 0 with lane 1's:
                    // that spreads serial lanes across cores and balances lanes
                    // with differing core counts.  Chains stay intact inside a
                    // core, preserving per-core ordering and LUT reloads.
                    struct ChainRef {
                        const JobSlice* slice = nullptr;
                        const CoreRange* range = nullptr;
                    };
                    std::vector<ChainRef> chains;
                    std::vector<double> chain_cost;
                    std::size_t total = 0;
                    bool all_costed = true;
                    for (std::size_t l : participants) {
                        const JobSlice& lane_slice = lanes[l][k];
                        for (const CoreRange& range : lane_slice.ranges) {
                            chains.push_back(ChainRef{&lane_slice, &range});
                            total += range.count;
                            double cost = 0.0;
                            for (std::uint32_t q = 0; q < range.count; ++q) {
                                const double c = state_->tasks[
                                    lane_slice.order[range.start + q]].cost;
                                if (c <= 0.0) all_costed = false;
                                cost += c;
                            }
                            chain_cost.push_back(cost);
                        }
                    }
                    if (!all_costed) {
                        for (std::size_t ci = 0; ci < chains.size(); ++ci)
                            chain_cost[ci] =
                                static_cast<double>(chains[ci].range->count);
                    }
                    const std::size_t cores = std::min<std::size_t>(
                        max_cores, std::max<std::size_t>(1u, chains.size()));
                    // Greedy longest-chain-first assignment balances unequal
                    // chains (for example a serial multi-task sub-chain next to
                    // single-task parallel lanes) much better than round-robin,
                    // while every chain keeps its internal task order and LUT
                    // reloads unchanged. Chains in one slice are independent.
                    std::vector<std::size_t> chain_order(chains.size());
                    for (std::size_t i = 0; i < chains.size(); ++i)
                        chain_order[i] = i;
                    std::stable_sort(chain_order.begin(), chain_order.end(),
                                     [&](std::size_t a, std::size_t b) {
                                         return chain_cost[a] > chain_cost[b];
                                     });
                    std::vector<std::vector<std::size_t>> assigned(cores);
                    std::vector<double> load(cores, 0.0);
                    for (std::size_t ci : chain_order) {
                        std::size_t best = 0;
                        for (std::size_t core = 1; core < cores; ++core)
                            if (load[core] < load[best]) best = core;
                        assigned[best].push_back(ci);
                        load[best] += chain_cost[ci];
                    }
                    JobSlice merged;
                    merged.order.reserve(total);
                    for (std::size_t core = 0; core < cores; ++core) {
                        const std::uint32_t merged_begin =
                            static_cast<std::uint32_t>(merged.order.size());
                        for (std::size_t ci : assigned[core]) {
                            const ChainRef& chain = chains[ci];
                            for (std::uint32_t q = 0; q < chain.range->count; ++q) {
                                merged.order.push_back(
                                    chain.slice->order[chain.range->start + q]);
                            }
                        }
                        merged.ranges.push_back(CoreRange{
                            merged_begin,
                            static_cast<std::uint32_t>(
                                merged.order.size() - merged_begin)});
                    }
                    merged.core_mask =
                        cores <= 1u
                            ? profile.default_core_mask
                            : ((std::uint32_t{1} << cores) - 1u);
                    built_slices.push_back(std::move(merged));
                }
                return true;
            };

            std::size_t pos = 0;
            std::size_t batch_index = 0;
            while (pos < task_count) {
                if (batch_index < state_->batches.size() &&
                    state_->batches[batch_index].begin == pos) {
                    const TaskBatch& batch = state_->batches[batch_index++];
                    if (append_batch(batch)) {
                        pos = batch.end;
                        continue;
                    }
                }
                std::size_t limit =
                    batch_index < state_->batches.size()
                        ? state_->batches[batch_index].begin
                        : task_count;
                if (limit <= pos) limit = task_count;
                auto range_slices = build_range_slices(pos, limit);
                for (JobSlice& slice : range_slices) {
                    built_slices.push_back(std::move(slice));
                }
                pos = limit;
            }
        }

        std::vector<SliceLayout> built_layouts(built_slices.size());
        for (std::size_t si = 0; si < built_slices.size(); ++si) {
            const JobSlice& slice = built_slices[si];
            const std::size_t count = slice.order.size();
            built_layouts[si].chunk_offsets.resize(count);
            std::uint64_t command_bytes = 0;
            for (std::size_t pos = 0; pos < count; ++pos) {
                built_layouts[si].chunk_offsets[pos] = command_bytes;
                command_bytes += align_up(
                    task_word_size(state_->tasks[slice.order[pos]]) *
                        sizeof(std::uint64_t),
                    pc.chunk_alignment);
            }
            if (command_bytes == 0 ||
                command_bytes > std::numeric_limits<std::uint32_t>::max()) {
                throw Error(ErrorCode::Unsupported,
                            "program command stream is too large");
            }
            built_layouts[si].command_bytes = command_bytes;
        }

        for (JobSlice& slice : built_slices) {
            slice.range_last.assign(slice.order.size(), 0);
            for (const CoreRange& range : slice.ranges) {
                if (range.count > 0)
                    slice.range_last[range.start + range.count - 1] = 1;
            }
        }
        state_->cached_plan = std::move(built_slices);
        state_->cached_plan_layouts = std::move(built_layouts);
        state_->cached_plan_generation = state_->generation;
    }
    const std::vector<JobSlice>& slices = state_->cached_plan;
    const std::vector<SliceLayout>& layouts = state_->cached_plan_layouts;

    bool reuse_cache =
        state_->cached_generation == state_->generation &&
        state_->cached_slices.size() == slices.size();
    if (reuse_cache) {
        for (std::size_t si = 0; si < slices.size(); ++si) {
            const ProgramState::CachedSlice& cached = state_->cached_slices[si];
            if (!cached.commands.valid() || !cached.descriptors.valid() ||
                cached.command_bytes != layouts[si].command_bytes ||
                cached.task_count != slices[si].order.size()) {
                reuse_cache = false;
                break;
            }
        }
    }
    if (!reuse_cache) {
        state_->cached_slices.clear();
        state_->cached_slices.resize(slices.size());
        state_->cached_generation = state_->generation;
    }

    for (std::size_t si = 0; si < slices.size(); ++si) {
        const JobSlice& slice = slices[si];
        const SliceLayout& layout = layouts[si];
        const std::size_t count = slice.order.size();
        ProgramState::CachedSlice& cached = state_->cached_slices[si];
        if (!reuse_cache) {
            cached.commands = detail::DeviceAccess::allocate(
                device, layout.command_bytes, 0);
            cached.descriptors = detail::DeviceAccess::allocate(
                device, count * sizeof(detail::RknpuTask),
                detail::kMemKernelMapping);
            cached.command_bytes = layout.command_bytes;
            cached.task_count = count;
        }
        const Buffer& commands = cached.commands;
        const Buffer& task_descriptors = cached.descriptors;

        const std::uint64_t command_dma = detail::BufferAccess::dma_address(commands);
        const std::uint64_t task_dma = detail::BufferAccess::dma_address(task_descriptors);
        if (command_dma + layout.command_bytes > (std::uint64_t{1} << 32) ||
            task_dma > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "submission buffers do not fit the 32-bit command window");
        }

        if (!reuse_cache) {
            std::vector<std::uint64_t> command_words(
                layout.command_bytes / sizeof(std::uint64_t), 0);
            std::vector<detail::RknpuTask> descriptors(count);
            for (std::size_t pos = 0; pos < count; ++pos) {
                const RawTask& task = state_->tasks[slice.order[pos]];
                const std::size_t word_offset =
                    layout.chunk_offsets[pos] / sizeof(std::uint64_t);
                std::memcpy(command_words.data() + word_offset,
                            task.body.data(),
                            task.body.size() * sizeof(std::uint64_t));
                std::uint64_t* tail =
                    command_words.data() + word_offset + task.body.size();
                if (!slice.range_last[pos]) {
                    const RawTask& next_task =
                        state_->tasks[slice.order[pos + 1]];
                    const std::uint64_t next_address =
                        command_dma + layout.chunk_offsets[pos + 1];
                    const std::uint64_t next_body_words = next_task.body.size();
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

                detail::RknpuTask& descriptor = descriptors[pos];
                descriptor.flags = task.flags;
                descriptor.op_idx = task.op_idx;
                descriptor.enable_mask = task.enable_mask;
                descriptor.int_mask = task.int_mask;
                descriptor.int_clear = task.int_clear;
                descriptor.int_status = 0;
                descriptor.regcfg_amount =
                    static_cast<std::uint32_t>(task.body.size());
                descriptor.regcfg_offset = 0;
                descriptor.regcmd_addr = command_dma + layout.chunk_offsets[pos];
            }
            commands.write(command_words.data(),
                           command_words.size() * sizeof(std::uint64_t));
            task_descriptors.write(descriptors.data(),
                                   descriptors.size() *
                                       sizeof(detail::RknpuTask));
        }

        detail::RknpuSubmit submit{};
        submit.flags = state_->job_flags;
        submit.timeout = kSubmitTimeoutMs;
        submit.task_number = static_cast<std::uint32_t>(count);
        submit.task_counter = submit.task_number;
        submit.priority = 1;
        submit.task_obj_addr =
            detail::BufferAccess::object_address(task_descriptors);
        submit.iommu_domain_id = 0;
        submit.task_base_addr = 0;
        submit.fence_fd = -1;
        submit.core_mask = slice.core_mask;
        if (profile.subcore_task_slots > 0) {
            const std::uint32_t slots = std::min<std::uint32_t>(
                profile.subcore_task_slots, 5u);
            const std::uint32_t used =
                static_cast<std::uint32_t>(slice.ranges.size());
            auto set_slot = [&](std::uint32_t slot, const CoreRange& range) {
                submit.subcore_task[slot] = {range.start, range.count};
            };
            if (used == 1) {
                if (slots > 0) set_slot(0, slice.ranges[0]);
            } else if (used == 2) {
                if (slots < 2) {
                    throw Error(ErrorCode::Unsupported,
                                "architecture profile lacks subcore slots for two cores");
                }
                set_slot(0, slice.ranges[0]);
                set_slot(1, slice.ranges[1]);
            } else {
                if (slots < 5) {
                    throw Error(ErrorCode::Unsupported,
                                "architecture profile lacks subcore slots for three cores");
                }
                set_slot(2, slice.ranges[0]);
                set_slot(3, slice.ranges[1]);
                set_slot(4, slice.ranges[2]);
            }
        }

        errno = 0;
        if (::ioctl(device->fd, detail::kIoctlSubmit, &submit) != 0) {
            const int error = errno;
            device->ioctl_failed = true;
            device->failure_reason =
                "submit failed: " + std::string(std::strerror(error));
            reset_device(device);
            const ErrorCode code =
                (error == ETIMEDOUT) ? ErrorCode::Timeout : ErrorCode::DeviceIo;
            throw Error(code, "RKNPU submit failed: " +
                                  std::string(std::strerror(error)));
        }

        // A job whose final task is the RK3566 PPU leaves the core in a state
        // that makes the next job hang until the core is reset. With multiple
        // slices (parallel groups + barriers), reset after any slice whose
        // final task requests it, not only after the whole Program.
        if (state_->tasks[slice.order.back()].reset_after_submit) {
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
}

}  // namespace rknpu
