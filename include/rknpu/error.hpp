// error.hpp - public error model for the RKNPU operator library
#pragma once

#include <stdexcept>
#include <string>

namespace rknpu {

enum class ErrorCode {
    InvalidArgument,
    Unsupported,
    DeviceNotFound,
    PermissionDenied,
    DeviceIo,
    OutOfMemory,
    Timeout,
    Busy,
    InvalidState,
    Internal,
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message);

    ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

const char* to_string(ErrorCode code) noexcept;

}  // namespace rknpu
