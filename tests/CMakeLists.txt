add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE rknpu)
add_test(NAME types COMMAND test_types)

add_executable(test_device_smoke test_device_smoke.cpp)
target_link_libraries(test_device_smoke PRIVATE rknpu)
add_test(NAME device_smoke COMMAND test_device_smoke)
set_tests_properties(device_smoke PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
)

add_executable(test_architecture test_architecture.cpp)
target_link_libraries(test_architecture PRIVATE rknpu)
target_include_directories(test_architecture PRIVATE ../src)
add_test(NAME architecture COMMAND test_architecture)

add_executable(test_rk3588_host test_rk3588_host.cpp)
target_link_libraries(test_rk3588_host PRIVATE rknpu)
target_include_directories(test_rk3588_host PRIVATE ../src)
add_test(NAME rk3588_host_layout_regs COMMAND test_rk3588_host)
set_tests_properties(rk3588_host_layout_regs PROPERTIES
    LABELS "host"
    TIMEOUT 20
)

add_executable(test_rk3588_matmul test_rk3588_matmul.cpp)
target_link_libraries(test_rk3588_matmul PRIVATE rknpu)
target_include_directories(test_rk3588_matmul PRIVATE ../src)
add_test(NAME rk3588_fp16_matmul COMMAND test_rk3588_matmul)
set_tests_properties(rk3588_fp16_matmul PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 40
)

add_executable(test_rk3588_pool test_rk3588_pool.cpp)
target_link_libraries(test_rk3588_pool PRIVATE rknpu)
target_include_directories(test_rk3588_pool PRIVATE ../src)
add_test(NAME rk3588_pool_upsample COMMAND test_rk3588_pool)
set_tests_properties(rk3588_pool_upsample PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 60
)

add_executable(test_rk3588_softmax test_rk3588_softmax.cpp)
target_link_libraries(test_rk3588_softmax PRIVATE rknpu)
target_include_directories(test_rk3588_softmax PRIVATE ../src)
add_test(NAME rk3588_softmax COMMAND test_rk3588_softmax)
set_tests_properties(rk3588_softmax PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 120
)

add_executable(test_rk3588_layout test_rk3588_layout.cpp)
target_link_libraries(test_rk3588_layout PRIVATE rknpu)
target_include_directories(test_rk3588_layout PRIVATE ../src)
add_test(NAME rk3588_layout_transforms COMMAND test_rk3588_layout)
set_tests_properties(rk3588_layout_transforms PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 120
)

add_executable(test_rk3588_conv test_rk3588_conv.cpp)
target_link_libraries(test_rk3588_conv PRIVATE rknpu)
target_include_directories(test_rk3588_conv PRIVATE ../src)
add_test(NAME rk3588_conv COMMAND test_rk3588_conv)
set_tests_properties(rk3588_conv PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 300
)

add_executable(test_rk3588_int8_conv test_rk3588_int8_conv.cpp)
target_link_libraries(test_rk3588_int8_conv PRIVATE rknpu)
target_include_directories(test_rk3588_int8_conv PRIVATE ../src)
add_test(NAME rk3588_int8_conv COMMAND test_rk3588_int8_conv)
set_tests_properties(rk3588_int8_conv PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 300
)

add_executable(test_rk3588_conv_parallel test_rk3588_conv_parallel.cpp)
target_link_libraries(test_rk3588_conv_parallel PRIVATE rknpu)
target_include_directories(test_rk3588_conv_parallel PRIVATE ../src)
add_test(NAME rk3588_conv_parallel COMMAND test_rk3588_conv_parallel)
set_tests_properties(rk3588_conv_parallel PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 120
)

add_executable(test_rk3588_copy test_rk3588_copy.cpp)
target_link_libraries(test_rk3588_copy PRIVATE rknpu)
target_include_directories(test_rk3588_copy PRIVATE ../src)
add_test(NAME rk3588_concat_split COMMAND test_rk3588_copy)
set_tests_properties(rk3588_concat_split PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 40
)

add_executable(test_rk3588_ew test_rk3588_ew.cpp)
target_link_libraries(test_rk3588_ew PRIVATE rknpu)
target_include_directories(test_rk3588_ew PRIVATE ../src)
add_test(NAME rk3588_fp16_ew COMMAND test_rk3588_ew)
set_tests_properties(rk3588_fp16_ew PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 40
)

add_executable(test_fp16_matmul test_fp16_matmul.cpp)
target_link_libraries(test_fp16_matmul PRIVATE rknpu)
target_include_directories(test_fp16_matmul PRIVATE ../src)
add_test(NAME fp16_matmul COMMAND test_fp16_matmul)
set_tests_properties(fp16_matmul PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 15
)

add_executable(test_fp16_conv1x1 test_fp16_conv1x1.cpp)
target_link_libraries(test_fp16_conv1x1 PRIVATE rknpu)
target_include_directories(test_fp16_conv1x1 PRIVATE ../src)
add_test(NAME fp16_conv1x1 COMMAND test_fp16_conv1x1)
set_tests_properties(fp16_conv1x1 PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 15
)

add_executable(test_fp16_conv3x3 test_fp16_conv3x3.cpp)
target_link_libraries(test_fp16_conv3x3 PRIVATE rknpu)
target_include_directories(test_fp16_conv3x3 PRIVATE ../src)
add_test(NAME fp16_conv3x3 COMMAND test_fp16_conv3x3)
set_tests_properties(fp16_conv3x3 PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 15
)

add_executable(test_fp16_depthwise test_fp16_depthwise.cpp)
target_link_libraries(test_fp16_depthwise PRIVATE rknpu)
target_include_directories(test_fp16_depthwise PRIVATE ../src)
add_test(NAME fp16_depthwise COMMAND test_fp16_depthwise)
set_tests_properties(fp16_depthwise PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 15
)

add_executable(test_fp16_conv_silu test_fp16_conv_silu.cpp)
target_link_libraries(test_fp16_conv_silu PRIVATE rknpu)
target_include_directories(test_fp16_conv_silu PRIVATE ../src)
add_test(NAME fp16_conv_silu COMMAND test_fp16_conv_silu)
set_tests_properties(fp16_conv_silu PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 15
)

add_executable(test_fp16_conv_tiling test_fp16_conv_tiling.cpp)
target_link_libraries(test_fp16_conv_tiling PRIVATE rknpu)
target_include_directories(test_fp16_conv_tiling PRIVATE ../src)
target_compile_options(test_fp16_conv_tiling PRIVATE -O2)
add_test(NAME fp16_conv_tiling COMMAND test_fp16_conv_tiling)
set_tests_properties(fp16_conv_tiling PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 60
)

add_executable(test_fp16_maxpool test_fp16_maxpool.cpp)
target_link_libraries(test_fp16_maxpool PRIVATE rknpu)
target_include_directories(test_fp16_maxpool PRIVATE ../src)
add_test(NAME fp16_maxpool COMMAND test_fp16_maxpool)
set_tests_properties(fp16_maxpool PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 40
)

add_executable(test_ppu_cleanup test_ppu_cleanup.cpp)
target_link_libraries(test_ppu_cleanup PRIVATE rknpu)
target_include_directories(test_ppu_cleanup PRIVATE ../src)
add_test(NAME ppu_cleanup COMMAND test_ppu_cleanup)
set_tests_properties(ppu_cleanup PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 20
)

add_executable(test_fp16_upsample test_fp16_upsample.cpp)
target_link_libraries(test_fp16_upsample PRIVATE rknpu)
target_include_directories(test_fp16_upsample PRIVATE ../src)
add_test(NAME fp16_upsample COMMAND test_fp16_upsample)
set_tests_properties(fp16_upsample PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_fp16_concat test_fp16_concat.cpp)
target_link_libraries(test_fp16_concat PRIVATE rknpu)
target_include_directories(test_fp16_concat PRIVATE ../src)
add_test(NAME fp16_concat COMMAND test_fp16_concat)
set_tests_properties(fp16_concat PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_fp16_ew test_fp16_ew.cpp)
target_link_libraries(test_fp16_ew PRIVATE rknpu)
target_include_directories(test_fp16_ew PRIVATE ../src)
add_test(NAME fp16_ew COMMAND test_fp16_ew)
set_tests_properties(fp16_ew PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_layout test_layout.cpp)
target_link_libraries(test_layout PRIVATE rknpu)
target_include_directories(test_layout PRIVATE ../src)
add_test(NAME layout_packing COMMAND test_layout)
set_tests_properties(layout_packing PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "host"
    TIMEOUT 20
)

add_executable(test_program_api test_program_api.cpp)
target_link_libraries(test_program_api PRIVATE rknpu)
target_include_directories(test_program_api PRIVATE ../src)
add_test(NAME program_api COMMAND test_program_api)
set_tests_properties(program_api PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_silu_scaled test_silu_scaled.cpp)
target_link_libraries(test_silu_scaled PRIVATE rknpu)
target_include_directories(test_silu_scaled PRIVATE ../src)
add_test(NAME silu_scaled COMMAND test_silu_scaled)
set_tests_properties(silu_scaled PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_conv_add test_conv_add.cpp)
target_link_libraries(test_conv_add PRIVATE rknpu)
target_include_directories(test_conv_add PRIVATE ../src)
add_test(NAME conv_add COMMAND test_conv_add)
set_tests_properties(conv_add PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_feature_view test_feature_view.cpp)
target_link_libraries(test_feature_view PRIVATE rknpu)
target_include_directories(test_feature_view PRIVATE ../src)
add_test(NAME feature_view COMMAND test_feature_view)
set_tests_properties(feature_view PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 20
)

add_executable(test_exp_lut test_exp_lut.cpp)
target_link_libraries(test_exp_lut PRIVATE rknpu)
target_include_directories(test_exp_lut PRIVATE ../src)
add_test(NAME exp_lut COMMAND test_exp_lut)
set_tests_properties(exp_lut PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 20
)

add_executable(test_fp16_conv_c3 test_fp16_conv_c3.cpp)
target_link_libraries(test_fp16_conv_c3 PRIVATE rknpu)
target_include_directories(test_fp16_conv_c3 PRIVATE ../src)
add_test(NAME fp16_conv_c3 COMMAND test_fp16_conv_c3)
set_tests_properties(fp16_conv_c3 PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 40
)

add_executable(test_softmax test_softmax.cpp)
target_link_libraries(test_softmax PRIVATE rknpu)
target_include_directories(test_softmax PRIVATE ../src)
add_test(NAME softmax COMMAND test_softmax)
set_tests_properties(softmax PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 60
)

add_executable(test_conv_lowc test_conv_lowc.cpp)
target_link_libraries(test_conv_lowc PRIVATE rknpu)
target_include_directories(test_conv_lowc PRIVATE ../src)
add_test(NAME conv_lowc COMMAND test_conv_lowc)
set_tests_properties(conv_lowc PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 30
)

add_executable(test_layout_transform test_layout_transform.cpp)
target_link_libraries(test_layout_transform PRIVATE rknpu)
target_include_directories(test_layout_transform PRIVATE ../src)
add_test(NAME layout_transform COMMAND test_layout_transform)
set_tests_properties(layout_transform PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 60
)

add_executable(test_attention_block test_attention_block.cpp)
target_link_libraries(test_attention_block PRIVATE rknpu)
target_include_directories(test_attention_block PRIVATE ../src)
add_test(NAME attention_block COMMAND test_attention_block)
set_tests_properties(attention_block PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 120
)

add_executable(test_sppf_block test_sppf_block.cpp)
target_link_libraries(test_sppf_block PRIVATE rknpu)
target_include_directories(test_sppf_block PRIVATE ../src)
add_test(NAME sppf_block COMMAND test_sppf_block)
set_tests_properties(sppf_block PROPERTIES
    SKIP_RETURN_CODE 77
    LABELS "hardware"
    TIMEOUT 120
)

add_executable(test_npu_monitor test_npu_monitor.cpp ../tools/npu_monitor.cpp)
target_include_directories(test_npu_monitor PRIVATE ../tools)
target_compile_options(test_npu_monitor PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME npu_monitor COMMAND test_npu_monitor)
set_tests_properties(npu_monitor PROPERTIES
    LABELS "host"
    TIMEOUT 20
)
