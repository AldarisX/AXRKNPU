// soc_gate.hpp - tests that call a concrete encoder only run on a SoC whose
// backend has been implemented and verified.
#pragma once

#include "rknpu/device.hpp"

#include <cstdio>

namespace test_support {

inline int skip_unless_rk356x(const rknpu::Device& device) {
    const rknpu::DeviceInfo& info = device.info();
    if (info.soc != rknpu::Soc::Rk3566 && info.soc != rknpu::Soc::Rk3568) {
        std::printf("skipped: no verified encoder backend for %s (%u NPU cores)\n",
                    rknpu::to_string(info.soc), info.npu_cores);
        return 77;
    }
    return 0;
}

inline int skip_unless_rk3588(const rknpu::Device& device) {
    const rknpu::DeviceInfo& info = device.info();
    if (info.soc != rknpu::Soc::Rk3588) {
        std::printf("skipped: RK3588 test on %s\n",
                    rknpu::to_string(info.soc));
        return 77;
    }
    return 0;
}

}  // namespace test_support
