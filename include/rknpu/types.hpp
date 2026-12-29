// types.hpp - dtype and logical tensor shape
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace rknpu {

enum class DType {
    Float16,
};

// Plane padding choice for feature tensors. The channel atom size (C2) and
// the aligned plane size are chosen by the SoC backend. `Compact` stores
// exactly H*W logical pixels per channel group; `Aligned` pads each plane to
// the backend's feature alignment (RK356x C2=4: align4(H*W) pixels; RK3588
// C2=8: no plane tail padding).
enum class FeatureLayout {
    Compact,
    Aligned,
};

// Physical storage of a Tensor. Contiguous tensors use the ordinary logical
// row-major layout [..]. Feature tensors are created by
// Device::create_feature_tensor and hold one FP16 sample [C][H][W] in the
// architecture's aligned C2 feature layout; use Device::write_feature /
// read_feature for host I/O instead of the raw Tensor bytes.
enum class TensorKind {
    Contiguous,
    Feature,
};

std::size_t dtype_size(DType dtype);
const char* to_string(DType dtype);

// Logical tensor shape. Dimensions are positive. Physical NPU layouts are
// deliberately not part of this type.
class Shape {
public:
    Shape() = default;
    Shape(std::initializer_list<int64_t> dims);
    explicit Shape(std::vector<int64_t> dims);

    const std::vector<int64_t>& dims() const noexcept { return dims_; }
    std::size_t rank() const noexcept { return dims_.size(); }
    int64_t operator[](std::size_t i) const { return dims_.at(i); }
    std::size_t element_count() const;
    std::string str() const;

    bool operator==(const Shape& other) const noexcept { return dims_ == other.dims_; }
    bool operator!=(const Shape& other) const noexcept { return !(*this == other); }

private:
    std::vector<int64_t> dims_;
};

struct TensorInfo {
    Shape shape;
    DType dtype = DType::Float16;
};

std::size_t tensor_bytes(const TensorInfo& info);

}  // namespace rknpu
