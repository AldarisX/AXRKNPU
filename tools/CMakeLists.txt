add_executable(rknpu_replay_capture replay_capture.cpp)
target_link_libraries(rknpu_replay_capture PRIVATE rknpu)
target_include_directories(rknpu_replay_capture PRIVATE ../src)
target_compile_options(rknpu_replay_capture PRIVATE -Wall -Wextra -Wpedantic)

add_executable(rknpu_top rknpu_top.cpp npu_monitor.cpp)
target_include_directories(rknpu_top PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(rknpu_top PRIVATE -Wall -Wextra -Wpedantic)
