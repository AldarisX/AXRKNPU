// capability.hpp - SoC identification and coarse device capabilities
#pragma once

namespace rknpu {

enum class Soc {
    Unknown,
    Rk3566,
    Rk3568,
    Rk3588,
};

inline const char* to_string(Soc soc) noexcept {
    switch (soc) {
        case Soc::Unknown:
            return "unknown";
        case Soc::Rk3566:
            return "rk3566";
        case Soc::Rk3568:
            return "rk3568";
        case Soc::Rk3588:
            return "rk3588";
    }
    return "unknown";
}

}  // namespace rknpu
