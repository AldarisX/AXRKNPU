// architecture.hpp - RK3588 architecture backend
#pragma once

#include "arch/machine.hpp"

namespace rknpu::arch {

std::unique_ptr<Architecture> make_rk3588_architecture();

}  // namespace rknpu::arch
