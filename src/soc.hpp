// soc.hpp - host SoC identification from the device tree
#pragma once

#include "rknpu/capability.hpp"

namespace rknpu::detail {

Soc detect_host_soc() noexcept;

}  // namespace rknpu::detail
