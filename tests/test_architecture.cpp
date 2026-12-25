#include "arch/machine.hpp"

#include "rknpu/capability.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>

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
        require(rk3588->pc_chain().amount_scale == 2, "RK3588 PC amount scale");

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
