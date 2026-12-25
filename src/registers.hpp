// registers.hpp - register command word encoding and the offsets used so far
#pragma once

#include <cstdint>

namespace rknpu::detail {

constexpr std::uint64_t kTargetNone = 0x0001;
constexpr std::uint64_t kTargetVersion = 0x0041;
constexpr std::uint64_t kTargetPc = 0x0081;
constexpr std::uint64_t kTargetPcReg = 0x0101;
constexpr std::uint64_t kTargetCna = 0x0201;
constexpr std::uint64_t kTargetCmac = 0x0401;
constexpr std::uint64_t kTargetCore = 0x0801;
constexpr std::uint64_t kTargetDpu = 0x1001;
constexpr std::uint64_t kTargetDpuRdma = 0x2001;
constexpr std::uint64_t kTargetPpu = 0x4001;
constexpr std::uint64_t kTargetPpuRdma = 0x8001;

// Register offsets are relative to their target block.
constexpr std::uint32_t kRegOperationEnable = 0x0008;
constexpr std::uint32_t kRegPcBaseAddress = 0x0010;
constexpr std::uint32_t kRegPcRegisterAmounts = 0x0014;

constexpr std::uint64_t encode_register(std::uint64_t target, std::uint32_t reg,
                                        std::uint32_t value) {
    return (target << 48) | (static_cast<std::uint64_t>(value) << 16) | reg;
}

}  // namespace rknpu::detail
