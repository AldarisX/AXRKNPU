// architecture.hpp - RK3566/RK3568 architecture backend
#pragma once

#include "arch/machine.hpp"

namespace rknpu::arch {

std::unique_ptr<Architecture> make_rk356x_architecture(Soc soc);

}  // namespace rknpu::arch
