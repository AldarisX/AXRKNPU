#include "arch/machine.hpp"

#include "rknpu/capability.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        auto rk3566 = rknpu::arch::make_architecture(rknpu::Soc::Rk3566);
        require(rk3566 != nullptr, "RK3566 architecture");
        const auto& p3566 = rk3566->profile();
        require(p3566.soc == rknpu::Soc::Rk3566, "RK3566 profile SoC");
        require(p3566.cores == 1, "RK3566 NPU core count");
        require(p3566.cbuf_banks == 8, "RK3566 CBUF bank count");
        require(p3566.cbuf_bank_bytes == 32768, "RK3566 CBUF bank size");
        require(p3566.subcore_task_slots == 0,
                "RK3566 submit uses the legacy task range");
        require(rk3566->pc_chain().amount_scale == 1, "RK3566 PC amount scale");
        require(rk3566->pc_chain().chunk_alignment == 128, "RK3566 PC chunk alignment");

        auto rk3568 = rknpu::arch::make_architecture(rknpu::Soc::Rk3568);
        require(rk3568 != nullptr, "RK3568 architecture");
        require(rk3568->profile().soc == rknpu::Soc::Rk3568, "RK3568 profile SoC");
        require(rk3568->profile().cores == 1, "RK3568 NPU core count");

        auto rk3588 = rknpu::arch::make_architecture(rknpu::Soc::Rk3588);
        require(rk3588 != nullptr, "RK3588 architecture");
        const auto& p3588 = rk3588->profile();
        require(p3588.soc == rknpu::Soc::Rk3588, "RK3588 profile SoC");
        require(p3588.cores == 3, "RK3588 must advertise three NPU cores");
        require(p3588.cbuf_banks == 12, "RK3588 CBUF bank count");
        require(p3588.cbuf_bank_bytes == 32768, "RK3588 CBUF bank size");
        require(p3588.mem_alloc_flags == 0x403,
                "RK3588 memory allocation flags");
        require(p3588.mem_core_mask == 1,
                "RK3588 memory core mask");
        require(p3588.subcore_task_slots == 5,
                "RK3588 explicit subcore routing slots");
        require(rk3588->pc_chain().amount_scale == 2, "RK3588 PC amount scale");
        require(rk3588->feature_storage_bytes(
                    16, 5, 3, rknpu::FeatureLayout::Aligned) == 480,
                "RK3588 C2=8 feature storage");

        // Host-side layout size queries and SoC-specific channel tiling plans.
        require(rk3566->compact_c3_storage_bytes(4, 5) == 128,
                "RK356x compact C3 storage bytes");
        require(rk3588->compact_c3_storage_bytes(4, 5) == 192,
                "RK3588 compact C3 storage bytes");
        require(rk3566->matmul_b_storage_bytes(400, 32) == 400u * 32u * 2u,
                "RK356x MatMul B storage bytes");
        require(rk3588->matmul_b_storage_bytes(400, 32) ==
                    416u * 32u * 2u,
                "RK3588 MatMul B storage bytes (N padded)");
        require(rk3588->matmul_b_storage_bytes(64, 400) ==
                    64u * 416u * 2u,
                "RK3588 MatMul B storage bytes (K padded)");

        auto conv_job = [](uint32_t h, uint32_t w, uint32_t cin,
                           uint32_t cout, uint32_t kernel, uint32_t stride,
                           uint32_t pad, bool depthwise) {
            rknpu::arch::Conv2dJob job;
            job.h = h;
            job.w = w;
            job.cin = cin;
            job.cout = cout;
            job.kernel = kernel;
            job.stride = stride;
            job.pad_top = pad;
            job.pad_bottom = pad;
            job.pad_left = pad;
            job.pad_right = pad;
            job.depthwise = depthwise;
            return job;
        };
        auto plan3566 = rk3566->conv2d_channel_plan(
            conv_job(80, 80, 512, 64, 3, 1, 1, false));
        require(plan3566.required && plan3566.chunks.size() == 2 &&
                    plan3566.chunks[0] == 256 && plan3566.chunks[1] == 256,
                "RK356x CNA channel tiling plan");
        auto plan3566_small = rk3566->conv2d_channel_plan(
            conv_job(80, 80, 128, 64, 3, 1, 1, false));
        require(!plan3566_small.required && plan3566_small.chunks.empty(),
                "RK356x no tiling below the CNA limit");
        auto plan3566_bad = rk3566->conv2d_channel_plan(
            conv_job(80, 80, 512, 8, 3, 1, 1, false));
        require(plan3566_bad.required && plan3566_bad.chunks.empty(),
                "RK356x tiling with unsupported output channels");

        auto plan3588 = rk3588->conv2d_channel_plan(
            conv_job(32, 72, 256, 16, 3, 2, 1, false));
        require(!plan3588.required && plan3588.chunks.empty(),
                "RK3588 single chunk when feasible even with many bands");
        auto plan3588_infeasible = rk3588->conv2d_channel_plan(
            conv_job(4, 36, 768, 16, 3, 1, 1, false));
        require(plan3588_infeasible.required &&
                    plan3588_infeasible.chunks.size() == 6 &&
                    plan3588_infeasible.chunks[0] == 128 &&
                    plan3588_infeasible.chunks[5] == 128,
                "RK3588 infeasible single chunk falls back to 128-channel tiling");
        auto plan3588_small = rk3588->conv2d_channel_plan(
            conv_job(8, 8, 16, 16, 3, 1, 1, false));
        require(!plan3588_small.required && plan3588_small.chunks.empty(),
                "RK3588 no tiling for small feature maps");
        auto plan3588_single = rk3588->conv2d_channel_plan(
            conv_job(20, 20, 512, 64, 3, 1, 1, false));
        require(!plan3588_single.required && plan3588_single.chunks.empty(),
                "RK3588 single task when two bands suffice");
        auto plan3588_dw = rk3588->conv2d_channel_plan(
            conv_job(32, 72, 256, 256, 3, 2, 1, true));
        require(!plan3588_dw.required && plan3588_dw.chunks.empty(),
                "RK3588 depthwise uses its own channel tiling");

        auto unknown = rknpu::arch::make_architecture(rknpu::Soc::Unknown);
        require(unknown != nullptr, "unknown architecture fallback");
        require(unknown->profile().cores == 0, "unknown SoC claims no cores");

        std::printf("architecture profile test passed\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "architecture profile test failed: %s\n", error.what());
        return 1;
    }
}
