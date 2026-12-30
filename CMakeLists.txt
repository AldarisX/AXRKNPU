cmake_minimum_required(VERSION 3.16)

project(rknpu_op LANGUAGES CXX)

option(RKNPU_BUILD_TESTS "Build hardware-independent and board tests" ON)
option(RKNPU_BUILD_TOOLS "Build reverse-engineering and replay tools" ON)

add_library(rknpu STATIC
    src/arch/registry.cpp
    src/arch/rk356x/architecture.cpp
    src/arch/rk356x/activation.cpp
    src/arch/rk356x/softmax.cpp
    src/arch/rk356x/conv.cpp
    src/arch/rk356x/layout.cpp
    src/arch/rk356x/matmul.cpp
    src/arch/rk356x/pool.cpp
    src/arch/rk356x/upsample.cpp
    src/arch/rk356x/concat.cpp
    src/arch/rk356x/elementwise.cpp
    src/arch/rk356x/host_layout.cpp
    src/arch/rk3588/architecture.cpp
    src/arch/rk3588/layout.cpp
    src/arch/rk3588/layout_transform.cpp
    src/arch/rk3588/softmax.cpp
    src/arch/rk3588/matmul.cpp
    src/arch/rk3588/matmul_regs.cpp
    src/arch/rk3588/elementwise.cpp
    src/arch/rk3588/copy.cpp
    src/arch/rk3588/activation.cpp
    src/arch/rk3588/conv.cpp
    src/arch/rk3588/conv_int8.cpp
    src/arch/rk3588/pool.cpp
    src/arch/rk3588/upsample.cpp
    src/device.cpp
    src/ops/fp16_conv.cpp
    src/ops/fp16_matmul.cpp
    src/ops/fp16_pool.cpp
    src/ops/fp16_upsample.cpp
    src/ops/fp16_concat.cpp
    src/ops/fp16_ew.cpp
    src/program.cpp
    src/program_ops.cpp
    src/soc.cpp
    src/types.cpp
)

target_compile_features(rknpu PUBLIC cxx_std_17)
target_include_directories(rknpu
    PUBLIC  include
    PRIVATE src
)
target_compile_options(rknpu PRIVATE -Wall -Wextra -Wpedantic)

if(RKNPU_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(RKNPU_BUILD_TOOLS)
    add_subdirectory(tools)
endif()
