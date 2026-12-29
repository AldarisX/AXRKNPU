#include "arch/rk3588/encoders.hpp"

#include "arch/rk3588/matmul_regs.hpp"
#include "access.hpp"
#include "program_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

std::uint64_t required_bytes(std::uint64_t elements,
                             std::uint64_t element_size) {
    if (elements >
        std::numeric_limits<std::uint64_t>::max() / element_size) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul tensor size overflows");
    }
    return elements * element_size;
}

}  // namespace

void encode_matmul(Program& program, const MatMulJob& job) {
    if (job.input == nullptr || job.weight == nullptr ||
        job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul input, weight and output buffers are required");
    }
    const Buffer& input = *job.input;
    const Buffer& native_weight = *job.weight;
    const Buffer& output = *job.output;
    if (!input.valid() || !native_weight.valid() || !output.valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 MatMul buffers are not valid");
    }

    const std::uint32_t m = job.m;
    const std::uint32_t k = job.k;
    const std::uint32_t n = job.n;
    const MatMulTilePlan plan = plan_matmul(m, k, n, job.a_native);

    // Native A and the output feature use 32-channel-aligned hardware
    // tiles; their feature tensors carry the matching 32-channel tail
    // padding.  The packed weight buffer is sized for align32(K)*align32(N).
    const std::uint32_t align_in =
        job.a_native ? ((k + 31u) & ~31u) : k;
    const std::uint32_t align_out = (n + 31u) & ~31u;
    const std::uint64_t a_bytes = required_bytes(
        static_cast<std::uint64_t>(m) * align_in, 2u);
    const std::uint64_t b_bytes = required_bytes(
        static_cast<std::uint64_t>(align_in) * align_out, 2u);
    const std::uint64_t c_bytes = required_bytes(
        static_cast<std::uint64_t>(m) * align_out, 2u);
    if (input.size_bytes() < a_bytes ||
        native_weight.size_bytes() < b_bytes ||
        output.size_bytes() < c_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 MatMul buffer is smaller than its logical tensor");
    }

    constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;
    const std::uint64_t a_base = BufferAccess::dma_address(input);
    const std::uint64_t b_base = BufferAccess::dma_address(native_weight);
    const std::uint64_t c_base = BufferAccess::dma_address(output);
    if (a_base == 0 || b_base == 0 || c_base == 0 ||
        a_base > kAddressLimit || b_base > kAddressLimit ||
        c_base > kAddressLimit ||
        a_bytes > kAddressLimit - a_base ||
        b_bytes > kAddressLimit - b_base ||
        c_bytes > kAddressLimit - c_base) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 MatMul buffer is outside the 32-bit command window");
    }

    ProgramAccess::retain(program, input);
    ProgramAccess::retain(program, native_weight);
    ProgramAccess::retain(program, output);

    // M tiles are independent (each writes discontiguous rows of the output
    // feature), so on the three-core RK3588 the scheduler may spread them
    // over several cores. Program::set_core_limit(1) keeps them serial.
    ParallelScope parallel_scope(program);
    std::uint32_t start = 0;
    while (start < m) {
        const std::uint32_t tile_m =
            std::min(plan.m_tile, m - start);
        // Native A/D layouts store an M row at a 16-byte offset inside each
        // C2=8 plane.  Normal A is row-major [M][K].
        const std::uint64_t a_offset = job.a_native
            ? static_cast<std::uint64_t>(start) * 16u
            : static_cast<std::uint64_t>(start) * k * 2u;
        const std::uint64_t c_offset =
            static_cast<std::uint64_t>(start) * 16u;
        const std::vector<std::uint64_t> body = build_matmul_body(
            tile_m, m, k, n, job.a_native, plan.plan_data_banks,
            a_base + a_offset, b_base, c_base + c_offset);
        if (body.size() != 108u) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 MatMul task body has an unexpected size");
        }

        RawTask task;
        task.body = body;
        task.op_idx = 0;
        task.enable_mask = 0x0du;
        task.int_mask = 0x300u;
        task.int_clear = 0x1ffffu;
        task.op_enable = 0x0du;
        ProgramAccess::append(program, std::move(task));
        start += tile_m;
    }
}

}  // namespace rknpu::arch::rk3588
