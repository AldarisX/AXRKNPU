#include "soc.hpp"

#include <fstream>
#include <iterator>
#include <string>

namespace rknpu::detail {

namespace {

bool try_read_compatible(const char* path, std::string& out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(file),
               std::istreambuf_iterator<char>());
    return !out.empty();
}

}  // namespace

Soc detect_host_soc() noexcept {
    try {
        for (const char* path : {"/proc/device-tree/compatible",
                                 "/sys/firmware/devicetree/base/compatible"}) {
            std::string compatible;
            if (!try_read_compatible(path, compatible)) {
                continue;
            }
            if (compatible.find("rockchip,rk3588") != std::string::npos) {
                return Soc::Rk3588;
            }
            if (compatible.find("rockchip,rk3568") != std::string::npos) {
                return Soc::Rk3568;
            }
            if (compatible.find("rockchip,rk3566") != std::string::npos) {
                return Soc::Rk3566;
            }
        }
    } catch (...) {
        // Detection is best-effort; an explicit OpenOptions::soc can override.
    }
    return Soc::Unknown;
}

}  // namespace rknpu::detail
