#include "rknpu/capability.hpp"
#include "rknpu/error.hpp"
#include "rknpu/types.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    using rknpu::DType;
    using rknpu::Error;
    using rknpu::ErrorCode;
    using rknpu::Shape;
    using rknpu::TensorInfo;
    using rknpu::dtype_size;
    using rknpu::tensor_bytes;

    require(dtype_size(DType::Float16) == 2, "FP16 element size");
    require(Shape({1, 3, 4, 4}).element_count() == 48, "shape element count");
    require(TensorInfo{Shape({2, 3}), DType::Float16}.shape.rank() == 2, "rank");
    require(tensor_bytes(TensorInfo{Shape({1, 2, 3, 4}), DType::Float16}) == 48,
            "tensor byte count");

    bool threw = false;
    try {
        Shape({1, 0, 4});
    } catch (const Error& error) {
        threw = error.code() == ErrorCode::InvalidArgument;
    }
    require(threw, "zero dimension must be rejected");

    threw = false;
    try {
        Shape({1, 2, 3}).element_count();
    } catch (...) {
        threw = true;
    }
    require(!threw, "valid shape must not throw");

    require(std::strcmp(rknpu::to_string(rknpu::Soc::Rk3566), "rk3566") == 0,
            "SoC string for RK3566");
    require(std::strcmp(rknpu::to_string(rknpu::Soc::Rk3588), "rk3588") == 0,
            "SoC string for RK3588");
    require(std::strcmp(rknpu::to_string(rknpu::Soc::Unknown), "unknown") == 0,
            "SoC string for unknown");

    return 0;
}
