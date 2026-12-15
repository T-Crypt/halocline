# DeepSeek-V4.1-Flash (halo-deep branch): the model library, its kernels and its tests. Included from the top-level
# CMakeLists.txt when HALO_MODELS names deepseek41.
add_library(model_deepseek41 STATIC src/models/deepseek41/adapter.cpp src/models/deepseek41/tokenizer/pretok_joyai.cpp
  src/models/deepseek41/pack.cpp src/models/deepseek41/model.cpp src/models/deepseek41/session.cpp
  src/models/deepseek41/layer_ops.cpp src/models/deepseek41/elastic.cpp src/models/deepseek41/ops_kernels.cpp
  src/models/deepseek41/tier.cpp src/models/deepseek41/file_reads.cpp src/models/deepseek41/prompt_host.cpp
  src/models/deepseek41/ops.cu src/models/deepseek41/prefill.cpp src/models/deepseek41/prefill_ffn.cpp
  src/models/deepseek41/prefill_ffn.cu src/models/deepseek41/attn_batch.cpp src/models/deepseek41/attn_dense.cu
  src/models/deepseek41/dspark.cpp src/models/deepseek41/dspark_kernels.cu
  src/models/deepseek41/peer/peer_experts.cpp src/models/deepseek41/peer/peer_share.cpp)
target_include_directories(model_deepseek41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_deepseek41 PUBLIC model tokenizer serve_shared deepseek41_kernels deepseek41_attn
  deepseek41_vision tiers mmq kernels core ${_gpu_runtime_target})

include(${CMAKE_CURRENT_SOURCE_DIR}/src/models/deepseek41/kernels/kernels.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/src/models/deepseek41/vision/vision.cmake)

if(BUILD_TESTING)
  foreach(_t dspark_parity ops_parity prefill_ffn_parity)
    add_executable(ds41_${_t} src/models/deepseek41/${_t}.cpp)
    target_include_directories(ds41_${_t} PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(ds41_${_t} PRIVATE model_deepseek41 ${_gpu_runtime_target})
    halo_gpu_test(NAME ds41_${_t} COMMAND ds41_${_t})
  endforeach()
  set_tests_properties(ds41_prefill_ffn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # host-only tests: tier policy, file reads, context policy, Engram rows, prompt chunk plan
  foreach(_t tier_policy_test context_policy_test engram_rows_test prefill_plan_test)
    add_executable(${_t} src/models/deepseek41/${_t}.cpp)
    target_include_directories(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(${_t} PRIVATE warnings)
    halo_cpu_test(NAME ${_t} COMMAND ${_t})
  endforeach()
  add_executable(file_reads_test src/models/deepseek41/file_reads_test.cpp src/models/deepseek41/file_reads.cpp)
  target_include_directories(file_reads_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(file_reads_test PRIVATE HALO_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(file_reads_test PRIVATE platform Threads::Threads)
  halo_cpu_test(NAME file_reads_test COMMAND file_reads_test)
endif()
