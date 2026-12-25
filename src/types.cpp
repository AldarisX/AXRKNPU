#include "rknpu/error.hpp"
#include "rknpu/types.hpp"

#include <limits>
#include <sstream>

namespace rknpu {

namespace {

std::string shape_error(const char* what) {
    return std::string("invalid tensor shape: ") + what;
}

}  // namespace

std::size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::Float16:
            return 2;
    }
    throw Error(ErrorCode::InvalidArgument, "unknown tensor dtype");
}

const char* to_string(DType dtype) {
    switch (dtype) {
        case DType::Float16:
            return "float16";
    }
    return "unknown";
}

Shape::Shape(std::initializer_list<int64_t> dims)
    : Shape(std::vector<int64_t>(dims)) {}

Shape::Shape(std::vector<int64_t> dims) : dims_(std::move(dims)) {
    if (dims_.empty()) {
        throw Error(ErrorCode::InvalidArgument, shape_error("rank must be at least one"));
    }
    for (int64_t d : dims_) {
        if (d <= 0) {
            throw Error(ErrorCode::InvalidArgument, shape_error("dimensions must be positive"));
        }
    }
}

std::size_t Shape::element_count() const {
    if (dims_.empty()) {
        throw Error(ErrorCode::InvalidArgument, shape_error("rank must be at least one"));
    }
    std::size_t count = 1;
    for (int64_t d : dims_) {
        if (d <= 0) {
            throw Error(ErrorCode::InvalidArgument, shape_error("dimensions must be positive"));
        }
        const auto ud = static_cast<uint64_t>(d);
        if (ud > std::numeric_limits<std::size_t>::max() / count) {
            throw Error(ErrorCode::InvalidArgument, shape_error("element count overflows size_t"));
        }
        count *= static_cast<std::size_t>(ud);
    }
    return count;
}

std::string Shape::str() const {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < dims_.size(); ++i) {
        if (i != 0) out << ',';
        out << dims_[i];
    }
    out << ']';
    return out.str();
}

std::size_t tensor_bytes(const TensorInfo& info) {
    const std::size_t elements = info.shape.element_count();
    const std::size_t element = dtype_size(info.dtype);
    if (elements > std::numeric_limits<std::size_t>::max() / element) {
        throw Error(ErrorCode::InvalidArgument, "tensor byte size overflows size_t");
    }
    return elements * element;
}

}  // namespace rknpu
