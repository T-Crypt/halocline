# Halocline (halo): an inference engine for one NVIDIA Ada GPU (sm_89) and the Qwen4 family.
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures" FORCE)
endif()
project(halocline VERSION 0.5.2 LANGUAGES C CXX CUDA)
add_compile_definitions(HALO_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(BUILD_TESTING "Build the tests and parity programs" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# HALO_PORTABLE: no absolute path of this machine is compiled in (a release archive). Off, a binary run from the build
# tree finds serve/, data/ and its sibling programs in the source and build trees it came from; on, only beside itself
# (<prefix>/bin) and in <prefix>/lib/halocline. tools/package_release.py wants a portable build.
option(HALO_PORTABLE "Compile in no absolute source or build paths (release builds)" OFF)
# __FILE__ and debug paths relative to the source tree in every build, so no machine's paths reach a binary
add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>)
if(BUILD_TESTING)
  enable_testing()
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_halo_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(halo_cpu_test)
  _halo_labelled_test(cpu ${ARGN})
endfunction()
function(halo_gpu_test)
  _halo_labelled_test(gpu ${ARGN})
endfunction()

# the CUDA language gives the .cu compile rules but not the imported targets, so `CUDA::cudart` is brought in
# explicitly for the host-side programs that call the runtime themselves
find_package(CUDAToolkit REQUIRED)
# One architecture, now and later: compute capability 8.9 (Ada, -DCMAKE_CUDA_ARCHITECTURES=89). Nothing in the build has
# thread-block clusters, bulk async copies or FP4 tensor cores.
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")
  if(NOT _base STREQUAL "89")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': Halocline builds for compute capability 8.9 (sm_89, Ada) only")
  endif()
endforeach()
set(HALO_CUDA_ARCHS_A 89-real)   # the targets that once took sm_120a's instructions build their Ada kernels
# The architectures the build holds device code for (include/halo/build_archs.hpp): the engine refuses a card of
# another one at start.
string(REPLACE ";" "," _halo_arch_list "${CMAKE_CUDA_ARCHITECTURES}")
add_compile_definitions(HALO_CUDA_ARCHS="${_halo_arch_list}")
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: halo needs CUDA 13.0 or newer")
endif()
message(STATUS "halo: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
set(_gpu_runtime_target CUDA::cudart)
set(_gpu_blas_target CUDA::cublas)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)

# HALO_MODELS: which models this build contains (all of them by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)

# The vector-extension flags per file; a run-time CPU probe decides which of these objects runs.
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
  # -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
  # only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx")

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp)
target_compile_definitions(model PRIVATE HALO_KNOWN_MODELS="${_halo_known}" HALO_BUILT_MODELS="${_halo_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

if(HALO_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/qfn_commands.cpp
  src/models/qwen4exp/serve/qfn_restore.cpp
  src/models/qwen4exp/serve/qfn_image.cpp
  src/models/qwen4exp/serve/qfn_prompt.cpp
  src/models/qwen4exp/serve/qfn_finish.cpp
  src/models/qwen4exp/serve/conversation.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/prompt_windows.cpp
  src/models/qwen4exp/serve/qfn_decode.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/qfn_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories})
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
endif()


if(HALO_MODEL_MISTRAL5)
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/model.cpp
  src/models/mistral5/bf16x.cpp
  src/models/mistral5/cpu_expert.cpp
  src/models/mistral5/vision.cpp src/models/mistral5/vision_cuda.cu
  src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/mxfp4.cu src/models/mistral5/kernels/mxfp8.cu
  src/models/mistral5/kernels/bf16x.cu
  src/models/mistral5/kernels/mxfp4_group.cu src/models/mistral5/kernels/mxfp4_prefill.cu src/models/mistral5/kernels/proj_rows.cu
  src/models/mistral5/kernels/indexer.cu src/models/mistral5/kernels/indexer_tc.cu src/models/mistral5/kernels/router.cu src/models/mistral5/kernels/fp8_cache.cu
  src/models/mistral5/kernels/kv_gather.cu src/models/mistral5/kernels/gdp_tc.cu
  src/models/mistral5/kernels/q8_prefill.cu)
target_include_directories(model_mistral5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC model tokenizer kernels vision_core platform tiers engine_session mmq Threads::Threads ${_gpu_runtime_target} ${_gpu_blas_target})
if(BUILD_TESTING)
  add_executable(mistral5_vision_decode_test tests/models/mistral5/vision_decode_test.cpp)
  target_include_directories(mistral5_vision_decode_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_vision_decode_test PRIVATE model_mistral5 warnings)
  halo_cpu_test(NAME mistral5_vision_decode_test COMMAND mistral5_vision_decode_test)
  set_tests_properties(mistral5_vision_decode_test PROPERTIES TIMEOUT 60)

  # --draft-vocab's file: strictly ascending int32 ids inside the vocabulary, every other shape a named refusal (host only)
  # --kv fp8 cache formats: E4M3 rounding, per-group power-of-two scales, 528/132-byte rows and byte math (host only)
  add_executable(mistral5_fp8_cache_test tests/models/mistral5/fp8_cache_test.cpp)
  target_include_directories(mistral5_fp8_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_fp8_cache_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_fp8_cache_test COMMAND mistral5_fp8_cache_test)
  set_tests_properties(mistral5_fp8_cache_test PROPERTIES TIMEOUT 60)
  # --kv-host byte accounting: pinned host bytes and scratch sizes (host only)
  add_executable(mistral5_host_kv_test tests/models/mistral5/host_kv_test.cpp)
  target_include_directories(mistral5_host_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_host_kv_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_host_kv_test COMMAND mistral5_host_kv_test)
  set_tests_properties(mistral5_host_kv_test PROPERTIES TIMEOUT 60)
  add_executable(mistral5_draft_vocab_test tests/models/mistral5/draft_vocab_test.cpp)
  target_include_directories(mistral5_draft_vocab_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_draft_vocab_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_draft_vocab_test COMMAND mistral5_draft_vocab_test)
  set_tests_properties(mistral5_draft_vocab_test PROPERTIES TIMEOUT 60)
  # the cross-chunk scratch slot reuse policy (host only)
  add_executable(mistral5_expert_slot_cache_test tests/models/mistral5/expert_slot_cache_test.cpp)
  target_include_directories(mistral5_expert_slot_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_expert_slot_cache_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_expert_slot_cache_test COMMAND mistral5_expert_slot_cache_test)
  set_tests_properties(mistral5_expert_slot_cache_test PROPERTIES TIMEOUT 60)
  # the verify window's state-slot commit schedule (host only)
  add_executable(mistral5_verify_state_test tests/models/mistral5/verify_state_test.cpp)
  target_include_directories(mistral5_verify_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_verify_state_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_verify_state_test COMMAND mistral5_verify_state_test)
  set_tests_properties(mistral5_verify_state_test PROPERTIES TIMEOUT 60)
  # the deferred verify-state restore protocol and hidden-copy timing (card)
  add_executable(mistral5_restore_overlap_test tests/models/mistral5/restore_overlap_test.cpp)
  target_include_directories(mistral5_restore_overlap_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_restore_overlap_test PRIVATE warnings ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_restore_overlap_test COMMAND mistral5_restore_overlap_test)
  set_tests_properties(mistral5_restore_overlap_test PROPERTIES TIMEOUT 60)
  # the parked-cell layout numbers and the store's cut and refusal rules (host only)
  add_executable(mistral5_parked_cells_test tests/models/mistral5/parked_cells_test.cpp)
  target_include_directories(mistral5_parked_cells_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_parked_cells_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_parked_cells_test COMMAND mistral5_parked_cells_test)
  set_tests_properties(mistral5_parked_cells_test PROPERTIES TIMEOUT 60)
  add_executable(mistral5_cvec_bf16_parity tests/models/mistral5/cvec_bf16_parity.cpp)
  target_include_directories(mistral5_cvec_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_cvec_bf16_parity PRIVATE kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_cvec_bf16_parity COMMAND mistral5_cvec_bf16_parity)
  set_tests_properties(mistral5_cvec_bf16_parity PROPERTIES TIMEOUT 60)
  add_executable(mistral5_draft_restore_test tests/models/mistral5/draft_restore_test.cpp)
  target_link_libraries(mistral5_draft_restore_test PRIVATE model_mistral5 warnings)
  halo_cpu_test(NAME mistral5_draft_log_flag_test COMMAND mistral5_draft_restore_test --flags)
  halo_gpu_test(NAME mistral5_draft_restore_test COMMAND mistral5_draft_restore_test)
  set_tests_properties(mistral5_draft_restore_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  # the GDP window wrappers' pre-launch guards, each run as a child process (host only)
  add_executable(mistral5_gdp_window_guard_test tests/models/mistral5/gdp_window_guard_test.cpp)
  target_include_directories(mistral5_gdp_window_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_gdp_window_guard_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_cpu_test(NAME mistral5_gdp_window_guard_test COMMAND mistral5_gdp_window_guard_test)
  set_tests_properties(mistral5_gdp_window_guard_test PROPERTIES TIMEOUT 60)
  # the GDP window kernels' bitwise parity with the per-token chain and the intermediate slot writes (card)
  add_executable(mistral5_gdp_window_test tests/models/mistral5/gdp_window_test.cpp tests/models/mistral5/gdp_reference.cu)
  target_include_directories(mistral5_gdp_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_gdp_window_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_gdp_window_test COMMAND mistral5_gdp_window_test)
  set_tests_properties(mistral5_gdp_window_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(mistral5_fused_native_parity_test tests/models/mistral5/fused_native_parity_test.cpp)
  target_include_directories(mistral5_fused_native_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_fused_native_parity_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_fused_native_parity_test COMMAND mistral5_fused_native_parity_test)
  set_tests_properties(mistral5_fused_native_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the GPU indexer top-k's total-order key against the CPU comparator (host only)
  # grouped MoE selection plan, fallback rule and combine order (host only)
  add_executable(mistral5_expert_group_test tests/models/mistral5/expert_group_test.cpp)
  target_include_directories(mistral5_expert_group_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_expert_group_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_expert_group_test COMMAND mistral5_expert_group_test)
  set_tests_properties(mistral5_expert_group_test PROPERTIES TIMEOUT 60)
  # the GDP graph capture/replay state machine and key composition (host only)
  add_executable(mistral5_graph_plan_test tests/models/mistral5/graph_plan_test.cpp)
  target_include_directories(mistral5_graph_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_graph_plan_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_graph_plan_test COMMAND mistral5_graph_plan_test)
  set_tests_properties(mistral5_graph_plan_test PROPERTIES TIMEOUT 60)
  # grouped MoE window parity: the plan helpers, the cache bookkeeping mirror and the cache-policy arms (host only)
  add_executable(mistral5_grouped_moe_parity_test tests/models/mistral5/grouped_moe_parity_test.cpp)
  target_include_directories(mistral5_grouped_moe_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_grouped_moe_parity_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_grouped_moe_parity_test COMMAND mistral5_grouped_moe_parity_test)
  set_tests_properties(mistral5_grouped_moe_parity_test PROPERTIES TIMEOUT 60)
  add_executable(mistral5_topk_key_test tests/models/mistral5/topk_key_test.cpp)
  target_include_directories(mistral5_topk_key_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_topk_key_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_topk_key_test COMMAND mistral5_topk_key_test)
  set_tests_properties(mistral5_topk_key_test PROPERTIES TIMEOUT 60)
  # the packed MXFP4 pair decoder the mxfp4 kernels use, against the scalar decoder and a double-precision reference
  # (host only)
  add_executable(mistral5_mxfp4_decoder_test tests/models/mistral5/mxfp4_decoder_test.cpp)
  target_include_directories(mistral5_mxfp4_decoder_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_mxfp4_decoder_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_mxfp4_decoder_test COMMAND mistral5_mxfp4_decoder_test)
  set_tests_properties(mistral5_mxfp4_decoder_test PROPERTIES TIMEOUT 60)
  # the short-prefix sparse-bypass predicate and the --diag-sparse-force parsing (host only)
  add_executable(mistral5_sparse_bypass_test tests/models/mistral5/sparse_bypass_test.cpp)
  target_include_directories(mistral5_sparse_bypass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_sparse_bypass_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_sparse_bypass_test COMMAND mistral5_sparse_bypass_test)
  set_tests_properties(mistral5_sparse_bypass_test PROPERTIES TIMEOUT 60)
  # the indexer score and top-k kernels on the card (run with ctest -L gpu)
  # --kv fp8 kernels: KV/indexer row writers, q quantization, score and sparse attention parity against the CPU (card)
  add_executable(mistral5_fp8_cache_gpu_test tests/models/mistral5/fp8_cache_gpu_test.cpp)
  target_include_directories(mistral5_fp8_cache_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_fp8_cache_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_fp8_cache_gpu_test COMMAND mistral5_fp8_cache_gpu_test)
  set_tests_properties(mistral5_fp8_cache_gpu_test PROPERTIES TIMEOUT 60)
  # --kv-host row gather and scratch attention against the full-cache attention (card)
  add_executable(mistral5_host_kv_gpu_test tests/models/mistral5/host_kv_gpu_test.cpp)
  target_include_directories(mistral5_host_kv_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_host_kv_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_host_kv_gpu_test COMMAND mistral5_host_kv_gpu_test)
  set_tests_properties(mistral5_host_kv_gpu_test PROPERTIES TIMEOUT 60)
  add_executable(mistral5_bf16x_test tests/models/mistral5/bf16x_test.cpp)
  target_include_directories(mistral5_bf16x_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_bf16x_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_bf16x_test COMMAND mistral5_bf16x_test)
  set_tests_properties(mistral5_bf16x_test PROPERTIES TIMEOUT 60)
  # a session reset's bounded cache clear: the dirty interval zeroed, the guard rows outside it intact (card)
  add_executable(mistral5_reset_extents_gpu_test tests/models/mistral5/reset_extents_gpu_test.cpp)
  target_include_directories(mistral5_reset_extents_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_reset_extents_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_reset_extents_gpu_test COMMAND mistral5_reset_extents_gpu_test)
  set_tests_properties(mistral5_reset_extents_gpu_test PROPERTIES TIMEOUT 120)
  add_executable(mistral5_indexer_test tests/models/mistral5/indexer_test.cpp)
  target_include_directories(mistral5_indexer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_indexer_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_indexer_test COMMAND mistral5_indexer_test)
  set_tests_properties(mistral5_indexer_test PROPERTIES TIMEOUT 120)
  # the multi-row indexer scorer against the single-row kernel: bits, causality, ties (card)
  add_executable(mistral5_indexer_rows_gpu_test tests/models/mistral5/indexer_rows_gpu_test.cpp)
  target_include_directories(mistral5_indexer_rows_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_indexer_rows_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_indexer_rows_gpu_test COMMAND mistral5_indexer_rows_gpu_test)
  set_tests_properties(mistral5_indexer_rows_gpu_test PROPERTIES TIMEOUT 120)
  add_executable(mistral5_router_test tests/models/mistral5/router_test.cpp)
  target_include_directories(mistral5_router_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_router_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_router_test COMMAND mistral5_router_test)
  set_tests_properties(mistral5_router_test PROPERTIES TIMEOUT 60)
  # large-block projection and grouped expert kernels against their small-row references (GPU, bitwise)
  add_executable(mistral5_prefill_parity_test tests/models/mistral5/prefill_parity_test.cpp)
  target_include_directories(mistral5_prefill_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_prefill_parity_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_prefill_parity_test COMMAND mistral5_prefill_parity_test)
  set_tests_properties(mistral5_prefill_parity_test PROPERTIES TIMEOUT 180)
  # the batched MTP history row kernels against their per-row kernels and a double CPU reference (GPU; also prints
  # one microbench line per kernel against the per-row path)
  add_executable(mistral5_mtp_history_rows_parity_test tests/models/mistral5/mtp_history_rows_parity_test.cpp)
  target_include_directories(mistral5_mtp_history_rows_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_mtp_history_rows_parity_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_mtp_history_rows_parity_test COMMAND mistral5_mtp_history_rows_parity_test)
  set_tests_properties(mistral5_mtp_history_rows_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # shared K/V tile attention against the per-head kernel, bitwise, and its resource readback (GPU)
  add_executable(mistral5_shared_kv_test tests/models/mistral5/shared_kv_test.cpp)
  target_include_directories(mistral5_shared_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_shared_kv_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_shared_kv_test COMMAND mistral5_shared_kv_test)
  set_tests_properties(mistral5_shared_kv_test PROPERTIES TIMEOUT 120)
  # the same file as a CPU arm: the drift report against the documented tolerance, no GPU needed
  add_executable(mistral5_shared_kv_cpu_test tests/models/mistral5/shared_kv_cpu_test.cpp)
  target_include_directories(mistral5_shared_kv_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_shared_kv_cpu_test PRIVATE warnings)
  halo_cpu_test(NAME mistral5_shared_kv_cpu_test COMMAND mistral5_shared_kv_cpu_test)
  set_tests_properties(mistral5_shared_kv_cpu_test PROPERTIES TIMEOUT 60)
  # the grouped expert kernels against the per-row kernel on 2..4-row windows, warm state and churn (GPU, bitwise)
  add_executable(mistral5_grouped_moe_parity_gpu_test tests/models/mistral5/grouped_moe_parity_gpu_test.cpp)
  target_include_directories(mistral5_grouped_moe_parity_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_grouped_moe_parity_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_grouped_moe_parity_gpu_test COMMAND mistral5_grouped_moe_parity_gpu_test)
  set_tests_properties(mistral5_grouped_moe_parity_gpu_test PROPERTIES TIMEOUT 180)
  # device-planned decode MoE tail: plan, grouped resident kernels, mapped CPU mailbox, wait and combine
  add_executable(mistral5_device_moe_gpu_test tests/models/mistral5/device_moe_gpu_test.cpp)
  target_include_directories(mistral5_device_moe_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(mistral5_device_moe_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_device_moe_gpu_test COMMAND mistral5_device_moe_gpu_test)
  set_tests_properties(mistral5_device_moe_gpu_test PROPERTIES TIMEOUT 180)
  add_executable(mistral5_native_prompt_group_test tests/models/mistral5/native_prompt_group_test.cpp)
  target_include_directories(mistral5_native_prompt_group_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_native_prompt_group_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_native_prompt_group_test COMMAND mistral5_native_prompt_group_test)
  set_tests_properties(mistral5_native_prompt_group_test PROPERTIES TIMEOUT 120)
  add_executable(mistral5_mxfp4_small_t_gpu_test tests/models/mistral5/mxfp4_small_t_gpu_test.cpp)
  target_include_directories(mistral5_mxfp4_small_t_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                         ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_mxfp4_small_t_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_mxfp4_small_t_gpu_test COMMAND mistral5_mxfp4_small_t_gpu_test)
  set_tests_properties(mistral5_mxfp4_small_t_gpu_test PROPERTIES TIMEOUT 180)
  add_executable(mistral5_colmajor_down_test tests/models/mistral5/colmajor_down_test.cpp)
  target_include_directories(mistral5_colmajor_down_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_colmajor_down_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_colmajor_down_test COMMAND mistral5_colmajor_down_test)
  set_tests_properties(mistral5_colmajor_down_test PROPERTIES TIMEOUT 120)
  # the short-prefix bypass: the sparse attention kernel's contiguous mode against the identity index table
  # (bitwise) and a double CPU reference, plus one fixed 12-token prompt through the engine in both forced
  # modes (needs a GPU; the engine part also needs a pack as argument or HALO_MISTRAL5_PACK, exit 77 without a GPU)
  add_executable(mistral5_sparse_bypass_gpu_test tests/models/mistral5/sparse_bypass_gpu_test.cpp)
  target_include_directories(mistral5_sparse_bypass_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mistral5_sparse_bypass_gpu_test PRIVATE model_mistral5 ${_gpu_runtime_target})
  halo_gpu_test(NAME mistral5_sparse_bypass_gpu_test COMMAND mistral5_sparse_bypass_gpu_test)
  set_tests_properties(mistral5_sparse_bypass_gpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
endif()

if(HALO_MODEL_QWEN35)
# The shared dense stack (hybrid GDN / gated attention layers, dense FFN) and the model built on it; qwen35 is its
# only model, so the stack is built with it
add_library(dense STATIC src/dense/model.cpp src/dense/forward.cpp src/dense/session.cpp src/dense/profile.cpp)
target_include_directories(dense PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(dense PUBLIC model kernels window_gemm mmq prefill_fp4_dense prefill_fp8 core warnings ${_gpu_runtime_target})
add_library(model_qwen35 STATIC src/models/qwen35/adapter.cpp)
target_include_directories(model_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen35 PUBLIC model tokenizer dense core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the session's running state through the shared checkpoint transfer and back (a 27B pack: argument or
  # HALO_QWEN35_PACK; skipped without one)
  add_executable(qwen35_checkpoint_round_trip tests/models/qwen35/checkpoint_round_trip.cpp)
  target_link_libraries(qwen35_checkpoint_round_trip PRIVATE model_qwen35 ${_gpu_runtime_target})
  halo_gpu_test(NAME qwen35_checkpoint_round_trip COMMAND qwen35_checkpoint_round_trip)
  set_tests_properties(qwen35_checkpoint_round_trip PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # the matrix types and shapes the 27B reads, and the re-convert refusal for a pack older than NVFP4_PLANES (host only)
  add_executable(qwen35_linear_types_test tests/models/qwen35/linear_types_test.cpp)
  target_include_directories(qwen35_linear_types_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_linear_types_test PRIVATE warnings)
  halo_cpu_test(NAME qwen35_linear_types_test COMMAND qwen35_linear_types_test)
  # --profile's table: the per-width means, each stage's share and the report's text (host only, no card)
  add_executable(dense_profile_test tests/dense/profile_report_test.cpp)
  target_include_directories(dense_profile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(dense_profile_test PRIVATE warnings)
  halo_cpu_test(NAME dense_profile_test COMMAND dense_profile_test)
  set_tests_properties(dense_profile_test PROPERTIES TIMEOUT 60)
  # the drafter's cache levers: their flag values, the ring's cells against the span a 16-row pass writes over, the
  # planner's bytes per format (the same kv_cell_bytes the planner calls), and the image check (host only)
  add_executable(qwen35_mtp_levers_test tests/models/qwen35/mtp_levers_test.cpp)
  target_include_directories(qwen35_mtp_levers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_mtp_levers_test PRIVATE dense ${_gpu_runtime_target})
  halo_cpu_test(NAME qwen35_mtp_levers_test COMMAND qwen35_mtp_levers_test)
  # the same levers end to end on a 27B pack: greedy tokens and row-0 logits are the default run's with --mtp-kv int8
  # and with --mtp-window 32768 over a prompt longer than the window; each arm prints its drafts' acceptance
  add_executable(qwen35_mtp_cache_test tests/models/qwen35/mtp_cache_test.cpp)
  target_link_libraries(qwen35_mtp_cache_test PRIVATE model_qwen35 ${_gpu_runtime_target})
  halo_gpu_test(NAME qwen35_mtp_cache_test COMMAND qwen35_mtp_cache_test)
  set_tests_properties(qwen35_mtp_cache_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 2400)
  # --draft-vocab's file, its flag rules, the row map and the planner's bytes for a draft head (host only)
  add_executable(qwen35_draft_vocab_test tests/models/qwen35/draft_vocab_test.cpp)
  target_include_directories(qwen35_draft_vocab_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen35_draft_vocab_test PRIVATE dense ${_gpu_runtime_target})
  halo_cpu_test(NAME qwen35_draft_vocab_test COMMAND qwen35_draft_vocab_test)
  set_tests_properties(qwen35_draft_vocab_test PROPERTIES TIMEOUT 60)
  # the gather itself on a synthetic Q6_K head: rows byte-identical, the subset's logits the full head's at those ids
  # bitwise through the same product, and the id map back (a card; no pack)
  add_executable(qwen35_draft_head_test tests/models/qwen35/draft_head_test.cpp)
  target_link_libraries(qwen35_draft_head_test PRIVATE dense ${_gpu_runtime_target})
  halo_gpu_test(NAME qwen35_draft_head_test COMMAND qwen35_draft_head_test)
  set_tests_properties(qwen35_draft_head_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
endif()

# The composition root links the built models and sees their ids (HALO_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
foreach(_m IN LISTS HALO_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC HALO_MODEL_${_up}=1)
endforeach()


add_executable(halocline-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(halocline-gguf PRIVATE artifact models)

add_executable(halocline-dequant src/artifact/dequant.cpp)
target_link_libraries(halocline-dequant PRIVATE artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(halocline-dequant PRIVATE DEQUANT_SELFTEST)
if(BUILD_TESTING)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE artifact)
  halo_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_include_directories(gguf_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(gguf_split_test PRIVATE artifact model)
  halo_cpu_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the adapter registry: lookup by architecture, geometry from metadata, the DeepSeek skeleton (synthetic)
  add_executable(adapter_registry_test tests/model/adapter_registry_test.cpp)
  target_include_directories(adapter_registry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(adapter_registry_test PRIVATE model)
  halo_cpu_test(NAME adapter_registry_test COMMAND adapter_registry_test)
  # the real adapters, through the program's registration (needs the CUDA runtime, not a GPU's work)
  add_executable(adapter_builtin_test tests/model/adapter_builtin_test.cpp)
  target_link_libraries(adapter_builtin_test PRIVATE models)
  halo_gpu_test(NAME adapter_builtin_test COMMAND adapter_builtin_test)
  # the batch window's staged share: the link floor, the pool rate and the slot cap
  add_executable(stage_rates_test tests/models/qwen4exp/stage_rates_test.cpp)
  target_include_directories(stage_rates_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  halo_cpu_test(NAME stage_rates_test COMMAND stage_rates_test)
  # shared code must not include a model; models must not include each other
  # a check of the tree's text, in bash and python3: Linux's run covers it for every platform
    add_test(NAME model_layering COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_model_layering.sh)
    set_property(TEST model_layering APPEND PROPERTY LABELS cpu)
  # the logit_bias protocol key: what parses and what is refused (host only)
  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  halo_cpu_test(NAME logit_bias_test COMMAND logit_bias_test)
endif()

# ---- plan ----------------------------------------------------------
# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

if(HALO_MODEL_QWEN4EXP)
add_executable(halocline-plan src/models/qwen4exp/plan/plan_main.cpp)
target_link_libraries(halocline-plan PRIVATE plan)
endif()

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/ram_load.cpp src/core/vmm.cpp src/core/elastic_arena.cpp src/core/graph.cpp src/core/weights.cpp src/core/direct_upload.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/staged_copy.cpp src/core/pcie_probe.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(halocline-device src/models/qwen4exp/plan/device_main.cpp)
target_link_libraries(halocline-device PRIVATE core)

if(HALO_MODEL_QWEN4EXP)
add_executable(halocline-load src/models/qwen4exp/plan/load_main.cpp)
target_link_libraries(halocline-load PRIVATE core kernels)
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/expert_fetch.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/bf16_gemv.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_bf16_q8.cu
                        src/kernels/cuda/bf16_proj.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/head_rows.cu
                        src/kernels/cuda/gqa_attn.cu
                        src/kernels/cuda/kv_q4_layout.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/cvec.cu
                        src/kernels/cvec_loader.cpp
                        src/ngram/ple_reader.cpp)
target_link_libraries(kernels PUBLIC core artifact)
if(HALO_MODEL_QWEN4EXP)
# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
if(BUILD_TESTING)
  add_executable(qsa_prompt_attn_parity tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp)
  target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE model_qwen4exp_kernels CUDA::cudart)
  halo_gpu_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 32768 2048 1)
  set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
if(BUILD_TESTING)
  add_executable(qsa_topk_active_parity tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp)
  target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_topk_active_parity PRIVATE model_qwen4exp_kernels CUDA::cudart)
  halo_gpu_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
  set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
endif()
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops_fn.cu
    src/models/qwen4exp/kernels/native_ple_postops_a3b.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# ---- engine -----------------------------------------------------
# The COMPOSED layer lives here and not in `core`, because it calls kernels and `kernels`
# already links `core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
# library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
# about arithmetic, and this one knows the ORDER the arithmetic happens in.
# ---- tiers: the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card) ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_cache.cpp src/core/conversation_store.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
if(HALO_MODEL_QWEN4EXP)
include(src/models/qwen4exp/qwen4exp.cmake)
endif()
if(BUILD_TESTING)
  if(HALO_MODEL_QWEN4EXP)
  add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
  target_link_libraries(file_expert_source_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME file_expert_source_test COMMAND file_expert_source_test)
  set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()

  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  halo_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
# file ranges to the GPU through unbuffered reads
if(BUILD_TESTING)
  add_executable(expert_cache_layered_test tests/core/expert_cache_layered_test.cpp)
  target_link_libraries(expert_cache_layered_test PRIVATE tiers)
  halo_gpu_test(NAME expert_cache_layered_test COMMAND expert_cache_layered_test)
  set_tests_properties(expert_cache_layered_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(elastic_arena_test tests/core/elastic_arena_test.cpp)
  target_link_libraries(elastic_arena_test PRIVATE core)
  halo_gpu_test(NAME elastic_arena_test COMMAND elastic_arena_test)
  set_tests_properties(elastic_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(elastic_arena_fault_test tests/core/elastic_arena_fault_test.cpp src/core/elastic_arena.cpp)
  target_include_directories(elastic_arena_fault_test PRIVATE include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(elastic_arena_fault_test PRIVATE warnings ${_gpu_runtime_target})
  target_link_options(elastic_arena_fault_test PRIVATE
    -Wl,--wrap=cudaMemset -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
  halo_cpu_test(NAME elastic_arena_fault_test COMMAND elastic_arena_fault_test)
  set_tests_properties(elastic_arena_fault_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 60)
endif()
if(BUILD_TESTING)
  add_executable(direct_upload_test tests/core/direct_upload_test.cpp)
  target_link_libraries(direct_upload_test PRIVATE core)
  halo_gpu_test(NAME direct_upload_test COMMAND direct_upload_test)
  set_tests_properties(direct_upload_test PROPERTIES TIMEOUT 60)
endif()
if(HALO_MODEL_QWEN4EXP)
# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
if(BUILD_TESTING)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_link_libraries(expert_profile_save_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
  set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
endif()
endif()
if(BUILD_TESTING)
  if(HALO_MODEL_QWEN4EXP)
  # the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
  add_executable(layout_check_test tests/core/layout_check_test.cpp)
  target_link_libraries(layout_check_test PRIVATE model_qwen4exp_engine core)
  halo_cpu_test(NAME layout_check_test COMMAND layout_check_test)
  # the expert layout text: real models' layouts and the refusals
  add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
  target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
  set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
  endif()
  # the conversation cache: retention bookkeeping (header-only), the memory budget, the snapshot's validation (host
  # only: CUDA is linked but never initialized) and its transfer-failure paths, and a snapshot round trip on a device
  add_executable(conversation_cache_test tests/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  halo_cpu_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  halo_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  halo_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  if(HALO_MODEL_QWEN4EXP)
  add_executable(conversation_validation_test tests/core/conversation_validation_test.cpp)
  target_link_libraries(conversation_validation_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME conversation_validation_test COMMAND conversation_validation_test)
  set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test tests/core/conversation_store_test.cpp)
  target_link_libraries(conversation_store_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  # The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls.
    add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
    target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
    target_link_options(conversation_transfer_test PRIVATE
      -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
      -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
    target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
    halo_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
    set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
  add_executable(conversation_snapshot_test tests/core/conversation_snapshot_test.cpp)
  target_link_libraries(conversation_snapshot_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the .halo reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE model_qwen4exp_engine)
  halo_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  # a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
  add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
  target_link_libraries(native_dense_ple_key_test PRIVATE model_qwen4exp_engine models)
  halo_gpu_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
  set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  # per-layer admission on a sized cache starts each layer in its own range
  add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
  target_link_libraries(expert_cache_per_layer_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
  set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
  target_link_libraries(expert_cache_segmented_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
  set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  add_executable(file_expert_homes_test tests/core/file_expert_homes_test.cpp)
  target_link_libraries(file_expert_homes_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME file_expert_homes_test COMMAND file_expert_homes_test)
  set_tests_properties(file_expert_homes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(file_expert_repin_test tests/core/file_expert_repin_test.cpp)
  target_link_libraries(file_expert_repin_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME file_expert_repin_test COMMAND file_expert_repin_test)
  set_tests_properties(file_expert_repin_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(kv_arena_test tests/core/kv_arena_test.cpp)
  target_link_libraries(kv_arena_test PRIVATE model_qwen4exp_engine)
  halo_gpu_test(NAME kv_arena_test COMMAND kv_arena_test)
  set_tests_properties(kv_arena_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
endif()

# `halo` (generate.cpp): the engine program that composes the components into a token.  The prompt arrives as
# ids, so a tokenizer is never on one side of a logit comparison.
# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).

add_library(serve_shared STATIC src/program/serve/commands.cpp
            src/program/probe_rates.cpp
            src/program/serve/protocol.cpp
            src/program/serve/runtime.cpp
            src/program/serve/request.cpp
            src/program/serve/request_finish.cpp
            src/program/serve/request_image.cpp
            src/program/serve/request_parse.cpp
            src/program/serve/request_prefill.cpp
            src/program/serve/request_restore.cpp
            src/program/serve/prompt_handles.cpp
            src/program/serve/session_engine.cpp
            src/program/cli/tokens.cpp
            src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec ${_gpu_runtime_target})

add_executable(halocline src/program/generate.cpp
                       src/program/generate/adapter.cpp
                       src/program/generate/configure.cpp
                       src/program/cli/arguments.cpp
                       src/program/cli/serve.cpp
                       src/program/cli/startup.cpp
                       src/program/cli/gpu.cpp)
halo_ship_to_bin(halocline)
target_include_directories(halocline PRIVATE ${_gpu_include_directories})
target_link_libraries(halocline PRIVATE models serve_shared engine_session ${_gpu_runtime_target})
# `halocline serve` runs the Python server from install_root() (<prefix>/lib/halocline, or the source tree for a build);
# the engine reads its expert profiles from data/profiles there.

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
# The commit stamp is refreshed on every build (not only at configure time), by a target that rewrites the header
# only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/halo_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
# the engine driven as a child process and the report logic, shared by halocline-bench and halocline-probe
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/probe_report.cpp src/program/probe_derive.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/host_rates.cpp
            src/program/gpu_select.cpp src/program/prompt_chunks.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform Threads::Threads)
# the GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# the C++ byte-level BPE tokenizer the engine runs on request text (CPU only)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_mistral.cpp src/program/tokenizer/tekken.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
if(BUILD_TESTING)
  # built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
  add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
                 src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_mistral.cpp
                 src/program/tokenizer/tekken.cpp src/program/tokenizer/unicode_flags.cpp)
  target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
  target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
  target_link_libraries(tokenizer_test PRIVATE warnings)
  add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
  target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
  halo_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
  set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)
  add_executable(tokens_test tests/program/tokens_test.cpp src/program/cli/tokens.cpp)
  target_include_directories(tokens_test PRIVATE include src)
  target_link_libraries(tokens_test PRIVATE warnings)
  halo_cpu_test(NAME tokens_test COMMAND tokens_test)
  set_tests_properties(tokens_test PROPERTIES TIMEOUT 60)
endif()
add_executable(halocline-bench src/program/bench_main.cpp)
halo_ship_to_bin(halocline-bench)
# the image encoder sidecar, bin/halocline-vision (its own project, built with this one)
add_subdirectory(tools/vision)
if(HALO_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp PUBLIC vision_cuda)
endif()
target_link_libraries(serve_shared PUBLIC vision_core)
if(HALO_MODEL_QWEN35)
  target_link_libraries(dense PUBLIC vision_cuda)
endif()
if(BUILD_TESTING)
  # the host half of the vision library needs no GPU: the decode guard is checked here
  add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
  target_link_libraries(vision_preprocess_test PRIVATE vision_core)
  halo_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
  # the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
  add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
  target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
  halo_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
  # FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
  add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
  target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
  halo_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
  # video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
  # where this machine has FFmpeg
  add_executable(video_test tests/vision/video_test.cpp)
  target_link_libraries(video_test PRIVATE vision_core warnings)
  halo_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
  # a prompt's rotary positions with pictures and video groups against the reference's get_rope_index
  add_executable(mrope_positions_test tests/vision/mrope_positions_test.cpp)
  target_link_libraries(mrope_positions_test PRIVATE vision_core warnings)
  halo_cpu_test(NAME mrope_positions_test COMMAND mrope_positions_test)
  # the CPU encoder's mapped projector against the old in-memory path: bit-identical embeddings (synthetic GGUF, no model)
  add_executable(vision_mapped_identity_test tests/vision/mapped_identity_test.cpp)
  target_link_libraries(vision_mapped_identity_test PRIVATE vision_core warnings)
  halo_cpu_test(NAME vision_mapped_identity_test COMMAND vision_mapped_identity_test)
  # the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
  find_path(HALO_FFMPEG_HEADERS libavformat/avformat.h)
  if(HALO_FFMPEG_HEADERS)
    add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
    target_include_directories(ffmpeg_abi_test PRIVATE include ${HALO_FFMPEG_HEADERS})
    halo_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
    set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
add_dependencies(halocline-bench halocline halocline-device git_stamp)
target_include_directories(halocline-bench PRIVATE ${CMAKE_BINARY_DIR}/stamp)
target_link_libraries(halocline-bench PRIVATE engine_session platform warnings ${CMAKE_DL_LIBS})
target_compile_definitions(halocline-bench PRIVATE
  HALO_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
  HALO_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")
if(NOT HALO_PORTABLE)   # a portable bench finds the engine, halocline-device and data/bench beside itself
  target_compile_definitions(halocline-bench PRIVATE
    HALO_BENCH_ENGINE="$<TARGET_FILE:halocline>"
    HALO_BENCH_DEVICE="$<TARGET_FILE:halocline-device>"
    HALO_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
    HALO_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# halocline-probe: starts the engine, measures its rates and cold decode speed, prints a report
add_executable(halocline-probe src/program/probe_main.cpp)
halo_ship_to_bin(halocline-probe)
add_dependencies(halocline-probe halocline)
target_link_libraries(halocline-probe PRIVATE engine_session platform warnings ${CMAKE_DL_LIBS})
if(NOT HALO_PORTABLE)
  target_compile_definitions(halocline-probe PRIVATE
    HALO_BENCH_ENGINE="$<TARGET_FILE:halocline>"
    HALO_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench")
endif()

# the model-pack tests below and the i-quant fixtures need python3; looked up before the first of them
find_package(Python3 COMPONENTS Interpreter QUIET)

if(BUILD_TESTING)
# `halocline --version` prints the project version and needs no GPU
halo_cpu_test(NAME cli_version_test COMMAND halocline --version)
set_tests_properties(cli_version_test PROPERTIES PASS_REGULAR_EXPRESSION "^halocline ${PROJECT_VERSION}\n$")

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DHALO_STDIN_STOP_MODEL=<pack>, with python3)
if(HALO_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  add_test(NAME stdin_stop_test
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                   $<TARGET_FILE:halocline> ${HALO_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                   ${HALO_STDIN_STOP_ARGS})
  set_property(TEST stdin_stop_test APPEND PROPERTY LABELS gpu)
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DHALO_GRAMMAR_MODEL=<pack>, with python3)
if(HALO_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  add_test(NAME grammar_engine_test
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                   $<TARGET_FILE:halocline> ${HALO_GRAMMAR_MODEL} ${HALO_GRAMMAR_ARGS})
  set_property(TEST grammar_engine_test APPEND PROPERTY LABELS gpu)
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DHALO_GRAMMAR_MODEL, with python3; -DHALO_GRAMMAR_BATCH_ARGS=<server args>)
if(HALO_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  add_test(NAME grammar_batch_test
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                   $<TARGET_FILE:halocline> ${HALO_GRAMMAR_MODEL} ${HALO_GRAMMAR_BATCH_ARGS})
  set_property(TEST grammar_batch_test APPEND PROPERTY LABELS gpu)
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

add_executable(dense_window_bench tests/kernels/dense_window_bench.cpp)
target_link_libraries(dense_window_bench PRIVATE kernels mmq ${_gpu_runtime_target})
add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)
set_tests_properties(dense_ops_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(nvfp4_planes_test tests/kernels/nvfp4_planes_test.cpp)
target_link_libraries(nvfp4_planes_test PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME nvfp4_planes_test COMMAND nvfp4_planes_test)
set_tests_properties(nvfp4_planes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gdn_seg_split_parity tests/kernels/gdn_seg_split_parity.cpp)
target_link_libraries(gdn_seg_split_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gdn_seg_split_parity COMMAND gdn_seg_split_parity)
set_tests_properties(gdn_seg_split_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels ${_gpu_runtime_target})
halo_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)
set_tests_properties(window_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# a second card planned as the main card gives its window products bit for bit (two GPUs; skipped without)
add_executable(window_gemm_two_gpu tests/kernels/window_gemm_two_gpu.cpp)
target_link_libraries(window_gemm_two_gpu PRIVATE window_gemm kernels ${_gpu_runtime_target})
halo_gpu_test(NAME window_gemm_two_gpu COMMAND window_gemm_two_gpu)
set_tests_properties(window_gemm_two_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES "${HALO_CUDA_ARCHS_A}")
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
halo_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gqa_attn_parity tests/kernels/gqa_attn_parity.cpp)
target_link_libraries(gqa_attn_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gqa_attn_parity COMMAND gqa_attn_parity)
set_tests_properties(gqa_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the K8V4 cache (K int8, V rotated q4_0) against a double-precision CPU reference: the write, the rotation, decode
# and prompt attention, and the BF16 prompt form (GPU)
# decode attention timing, window kernel against the 16-row tiles (a tool: run by hand under a GPU lease, not a ctest)
add_executable(gqa_decode_bench tests/kernels/gqa_decode_bench.cpp)
target_link_libraries(gqa_decode_bench PRIVATE kernels ${_gpu_runtime_target})

add_executable(gqa_k8v4_parity tests/kernels/gqa_k8v4_parity.cpp)
target_link_libraries(gqa_k8v4_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gqa_k8v4_parity COMMAND gqa_k8v4_parity)
set_tests_properties(gqa_k8v4_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a cache split in two places (K/V streaming): every attention kernel and the cache writes bitwise their one-buffer launches
add_executable(gqa_far_parity tests/kernels/gqa_far_parity.cpp)
target_link_libraries(gqa_far_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gqa_far_parity COMMAND gqa_far_parity)
set_tests_properties(gqa_far_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
# the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
# and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
# BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
# explicit even under parallel execution; a fixture-generation failure fails iq_parity with it (python3 is looked up
# above, before the model-pack tests).

# appending a community row to docs/community/benchmarks.json: formatting cases, and a byte comparison with
# tools/check_benchmarks.py --fix (python3)
add_executable(community_row_test tests/program/community_row_test.cpp)
target_link_libraries(community_row_test PRIVATE engine_session platform warnings)
halo_cpu_test(NAME community_row_test COMMAND community_row_test)
set_tests_properties(community_row_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
  if(HALO_MODEL_QWEN4EXP)
  halo_gpu_test(NAME generate_prompt_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                          --engine $<TARGET_FILE:halocline>
                          --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen3.8-FN-NVFP4.basalt)
  set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  halo_cpu_test(NAME community_row_fix_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/community_row_fix_test.py
                          $<TARGET_FILE:community_row_test> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(community_row_fix_test PROPERTIES TIMEOUT 60)
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  halo_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DHALO_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(HALO_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  halo_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${HALO_TOKENIZER_DIR} ${HALO_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                              /usr/bin/python3
                              python3)
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  halo_cpu_test(NAME iq_parity_fixtures
           COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                   --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  # exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
  set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
  halo_gpu_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  # the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
  halo_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(convert_tests PROPERTIES TIMEOUT 300)
  # the long-context KL-divergence bases (tools/depth_kld): headers, sizes and the per-depth plan, host only
  halo_cpu_test(NAME depth_kld_tests COMMAND ${_iq_python} -m unittest discover -s tools/depth_kld -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # the sampling-distribution gate (tools/sampling_dist): against a fake OpenAI endpoint on loopback, host only
  halo_cpu_test(NAME sampling_dist_tests COMMAND ${_iq_python} -m unittest discover -s tools/sampling_dist -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # the draft vocabulary builder (tools/draft_vocab): the ranking, the id file, the provenance (no pack, no regex)
  halo_cpu_test(NAME draft_vocab_tests COMMAND ${_iq_python} -m unittest discover -s tools/draft_vocab -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # tool-call breadth (tools/tool_calls): the labelled cases and the scorer, against a fake endpoint on loopback
  halo_cpu_test(NAME tool_calls_tests COMMAND ${_iq_python} -m unittest discover -s tools/tool_calls -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # the v1 -> v2 file migration on a tiny file
  halo_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "halo tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
                 "they need python3 with numpy and gguf-py")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
if(HALO_MODEL_QWEN4EXP)
# the decode GDN block against the per-stage verify kernels, bitwise (synthetic, GPU, no model; --bench)
add_executable(dec_gdn_parity tests/models/qwen4exp/kernels/dec_gdn_parity.cpp)
target_include_directories(dec_gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME dec_gdn_parity COMMAND dec_gdn_parity)
set_tests_properties(dec_gdn_parity PROPERTIES SKIP_RETURN_CODE 77)
halo_gpu_test(NAME dec_gdn_parity_a3b COMMAND dec_gdn_parity --a3b)   # the A3B width (n_embd 2048, NJ 8)
set_tests_properties(dec_gdn_parity_a3b PROPERTIES SKIP_RETURN_CODE 77)
# the route tail skip against a plain CPU rule: which entries it drops over random windows, tables and ranks (GPU, synthetic,
# no model; --bench times the window kernel)
add_executable(route_tail_skip_parity tests/models/qwen4exp/kernels/route_tail_skip_parity.cpp)
target_include_directories(route_tail_skip_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_tail_skip_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME route_tail_skip_parity COMMAND route_tail_skip_parity)
set_tests_properties(route_tail_skip_parity PROPERTIES SKIP_RETURN_CODE 77)
# the residency-biased router against native_router (lambda 0, bitwise) and a double-precision CPU rule (GPU, synthetic,
# no model; --bench times it beside the native router)
add_executable(route_prior_parity tests/models/qwen4exp/kernels/route_prior_parity.cpp)
target_include_directories(route_prior_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_prior_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME route_prior_parity COMMAND route_prior_parity)
set_tests_properties(route_prior_parity PROPERTIES SKIP_RETURN_CODE 77)
# the overlapped windows kernels: the list copy of a stage snapshot against a CPU copy, and the flag raised behind a
# stream writes (GPU, synthetic, no model; --bench)
add_executable(pair_snapshot_parity tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp)
target_include_directories(pair_snapshot_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(pair_snapshot_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME pair_snapshot_parity COMMAND pair_snapshot_parity)
set_tests_properties(pair_snapshot_parity PROPERTIES SKIP_RETURN_CODE 77)
# dense_tc (DEC_DTC) against native_mmvq: its columns' T contract bitwise, its error vs the dp4a kernels
add_executable(dense_tc_parity tests/models/qwen4exp/kernels/dense_tc_parity.cpp)
target_include_directories(dense_tc_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_tc_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME dense_tc_parity COMMAND dense_tc_parity)
set_tests_properties(dense_tc_parity PROPERTIES SKIP_RETURN_CODE 77)
# the DEC_COMMIT launches against the commit graph's per-layer calls, bitwise (synthetic, GPU; --bench)
add_executable(dec_commit_parity tests/models/qwen4exp/kernels/dec_commit_parity.cpp)
target_include_directories(dec_commit_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_commit_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME dec_commit_parity COMMAND dec_commit_parity)
halo_gpu_test(NAME dec_commit_finisher COMMAND dec_commit_parity --finisher)
halo_gpu_test(NAME dec_commit_lazy COMMAND dec_commit_parity --lazy)
endif()
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds old/new timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)
if(HALO_MODEL_QWEN4EXP)
# the prompt path's chunked DeltaNet recurrence against the token-serial kernel before it and a double-precision
# CPU reference, output and state (GPU, synthetic, no model; --bench adds timings)
add_executable(gdn_chunk_parity tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
target_link_libraries(gdn_chunk_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
target_include_directories(gdn_chunk_parity PRIVATE ${CMAKE_SOURCE_DIR}/include)
halo_gpu_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
# the hyper-connection reads and prompt-path products on matrices held only as 8-bit copies
# against the bf16 ones (GPU, synthetic, no model; --bench adds timings)
add_executable(hc8_parity tests/models/qwen4exp/kernels/hc8_parity.cpp)
target_include_directories(hc8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc8_parity PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME hc8_parity COMMAND hc8_parity)
# native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
# no model; --bench adds v1/new timings of a window's 48 calls in a graph)
add_executable(native_grouped_parity tests/models/qwen4exp/kernels/native_grouped_parity.cpp)
target_include_directories(native_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME native_grouped_parity COMMAND native_grouped_parity)
# dec_moe_glue (plan built inside, gate/up pair kernel, SwiGLU, down) bitwise vs native_expert_grouped, every covered pair
halo_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)
set_tests_properties(native_grouped_parity_glue PROPERTIES TIMEOUT 300)
# a layer whose gate and up rows differ in type: the decode kernels per half bitwise vs the uniform ones, the persistent
# kernel vs grouped, the CPU tier vs its row kernels, all against a double reference
add_executable(mixed_gu_parity tests/models/qwen4exp/kernels/mixed_gu_parity.cpp)
target_include_directories(mixed_gu_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mixed_gu_parity PRIVATE model_qwen4exp_kernels kernels_cpu ${_gpu_runtime_target})
halo_gpu_test(NAME mixed_gu_parity COMMAND mixed_gu_parity)
set_tests_properties(mixed_gu_parity PROPERTIES TIMEOUT 300)
add_executable(shared_expert_parity tests/models/qwen4exp/kernels/shared_expert_parity.cpp)
target_include_directories(shared_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(shared_expert_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

add_executable(dm_route_ada_parity tests/models/qwen4exp/kernels/dm_route_ada_parity.cpp)
target_include_directories(dm_route_ada_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dm_route_ada_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME dm_route_ada_parity COMMAND dm_route_ada_parity 2)
set_tests_properties(dm_route_ada_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(hc_fused_ada_parity tests/models/qwen4exp/kernels/hc_fused_ada_parity.cpp)
target_include_directories(hc_fused_ada_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_fused_ada_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME hc_fused_ada_parity COMMAND hc_fused_ada_parity 20 1 8 --check-only --stress 200)
set_tests_properties(hc_fused_ada_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(bf16_tc_parity tests/kernels/bf16_tc_parity.cpp)
target_include_directories(bf16_tc_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(bf16_tc_parity PRIVATE kernels ${_gpu_runtime_target})
add_executable(hc8_up_b16_parity tests/models/qwen4exp/kernels/hc8_up_b16_parity.cpp)
target_include_directories(hc8_up_b16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc8_up_b16_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME hc8_up_b16_parity COMMAND hc8_up_b16_parity)   # the BF16 up read (UD-Q8_K_XL)
set_tests_properties(hc8_up_b16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(hc_read_ada_parity tests/models/qwen4exp/kernels/hc_read_ada_parity.cpp)
target_include_directories(hc_read_ada_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(hc_read_ada_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME hc_read_ada_parity COMMAND hc_read_ada_parity 3)
set_tests_properties(hc_read_ada_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
halo_gpu_test(NAME hc_read_ada_parity_a3b COMMAND hc_read_ada_parity 3 --a3b)   # the A3B widths on the sm_89 read
set_tests_properties(hc_read_ada_parity_a3b PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(mid_chain_parity tests/models/qwen4exp/kernels/mid_chain_parity.cpp)
target_include_directories(mid_chain_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mid_chain_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME mid_chain_parity COMMAND mid_chain_parity 20)
set_tests_properties(mid_chain_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
halo_gpu_test(NAME mid_chain_parity_a3b COMMAND mid_chain_parity 20 --a3b)   # the A3B GDN widths on the sm_89 kernel
set_tests_properties(mid_chain_parity_a3b PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(gr_parity tests/models/qwen4exp/kernels/gr_parity.cpp)
target_include_directories(gr_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gr_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gr_parity COMMAND gr_parity --selftest)

add_executable(gdn_parity tests/models/qwen4exp/kernels/gdn_parity.cpp)
target_include_directories(gdn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(gdn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME gdn_parity COMMAND gdn_parity --selftest)

add_executable(s2_gemv_q8_parity tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp)
target_include_directories(s2_gemv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_gemv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)
endif()

add_executable(sampler_parity tests/kernels/sampler_parity.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
halo_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
halo_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)
if(HALO_MODEL_QWEN4EXP)
add_executable(rope_parity tests/models/qwen4exp/kernels/rope_parity.cpp)
target_include_directories(rope_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(rope_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME rope_parity COMMAND rope_parity --selftest)
endif()

add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

if(HALO_MODEL_QWEN4EXP)
# the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
add_executable(route_window_parity tests/models/qwen4exp/kernels/route_window_parity.cpp)
target_include_directories(route_window_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_window_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME route_window_parity COMMAND route_window_parity)

add_executable(router_top10_parity tests/models/qwen4exp/kernels/router_top10_parity.cpp)
target_include_directories(router_top10_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(router_top10_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

# the A3B router (top-8 of 256) against a host reference, and the dispatcher that picks it
add_executable(native_router_topk_parity tests/models/qwen4exp/kernels/native_router_topk_parity.cpp)
target_include_directories(native_router_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_router_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME native_router_topk_parity COMMAND native_router_topk_parity)
set_tests_properties(native_router_topk_parity PROPERTIES SKIP_RETURN_CODE 77)

add_executable(s_gemv_parity tests/models/qwen4exp/kernels/s_gemv_parity.cpp)
target_include_directories(s_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)
endif()

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

add_executable(bf16_gemv_parity tests/kernels/bf16_gemv_parity.cpp)
target_include_directories(bf16_gemv_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(bf16_gemv_parity PRIVATE kernels ${_gpu_runtime_target})
halo_gpu_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

if(HALO_MODEL_QWEN4EXP)
add_executable(s_gemv_q8k_parity tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp)
target_include_directories(s_gemv_q8k_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s_gemv_q8k_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

add_executable(qsa_parity tests/models/qwen4exp/kernels/qsa_parity.cpp)
target_include_directories(qsa_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_parity COMMAND qsa_parity --selftest)

# the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
# kernel's reach, with tied and with equal scores (synthetic, no model)
add_executable(qsa_scores_parity tests/models/qwen4exp/kernels/qsa_scores_parity.cpp)
target_include_directories(qsa_scores_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_scores_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_scores_parity COMMAND qsa_scores_parity 20)
endif()
add_executable(dequant_f16_parity tests/kernels/dequant_f16_parity.cpp)
target_include_directories(dequant_f16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dequant_f16_parity PRIVATE kernels artifact ${_gpu_runtime_target})
if(HALO_MODEL_QWEN4EXP)
add_executable(qsa_topk_parity tests/models/qwen4exp/kernels/qsa_topk_parity.cpp)
target_include_directories(qsa_topk_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_topk_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)

# ---- the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
# `ngram.cpp` is host-only but lives in `kernels` because `ple.cu` shares its geometry constants, and
# splitting them across two libraries would only add a layer.
#
# The dense section (extracted to a file), the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
# artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
# INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
# re-learning.
add_executable(ple_parity tests/models/qwen4exp/kernels/ple_parity.cpp)
target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
set(PLE_FIXTURE_DIR "" CACHE PATH "Directory containing the ple_in.bin and ple_out.bin parity fixtures")
if(PLE_FIXTURE_DIR)
  halo_gpu_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${PLE_FIXTURE_DIR}/ple_in.bin" --out "${PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
add_executable(kv_q8_parity tests/models/qwen4exp/kernels/kv_q8_parity.cpp)
target_include_directories(kv_q8_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q8_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME kv_q8_parity COMMAND kv_q8_parity)

# Decode attention for a few queries vs qsa_decode_attn_batch + the gate, bitwise (GPU, synthetic, no model).
add_executable(qsa_dec_attn_parity tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp)
target_include_directories(qsa_dec_attn_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_attn_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_dec_attn_parity COMMAND qsa_dec_attn_parity 20)
# qsa_decode_attn_batch at 12 and 8 query heads per KV head (Flash-Next, 35B-A3B) vs a CPU reference (GPU, synthetic).
add_executable(qsa_decode_attn_groups_parity tests/models/qwen4exp/kernels/qsa_decode_attn_groups_parity.cpp)
target_include_directories(qsa_decode_attn_groups_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_decode_attn_groups_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_decode_attn_groups_parity COMMAND qsa_decode_attn_groups_parity)
add_executable(qsa_dec_fused_parity tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp)
target_include_directories(qsa_dec_fused_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_dec_fused_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_dec_fused_parity COMMAND qsa_dec_fused_parity 20)
add_executable(qsa_seg_parity tests/models/qwen4exp/kernels/qsa_seg_parity.cpp)
target_include_directories(qsa_seg_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(qsa_seg_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME qsa_seg_parity COMMAND qsa_seg_parity 20)
add_executable(ple_win_parity tests/models/qwen4exp/kernels/ple_win_parity.cpp)
target_include_directories(ple_win_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_win_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME ple_win_parity COMMAND ple_win_parity 20)
add_executable(ple_key_rows_parity tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp)
target_include_directories(ple_key_rows_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_key_rows_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME ple_key_rows_parity COMMAND ple_key_rows_parity 20)
add_executable(q5k_head_parity tests/models/qwen4exp/kernels/q5k_head_parity.cpp)
target_include_directories(q5k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q5k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME q5k_head_parity COMMAND q5k_head_parity 20000 5)
add_executable(q80_proxy_parity tests/models/qwen4exp/kernels/q80_proxy_parity.cpp)
target_include_directories(q80_proxy_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_proxy_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME q80_proxy_parity COMMAND q80_proxy_parity 100000 200)
halo_gpu_test(NAME q80_proxy_parity_a3b COMMAND q80_proxy_parity 100000 200 --a3b)   # the A3B head (n_in 2048)
add_executable(q80_vhead_parity tests/models/qwen4exp/kernels/q80_vhead_parity.cpp)
target_include_directories(q80_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q80_vhead_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME q80_vhead_parity COMMAND q80_vhead_parity 20000 3)
halo_gpu_test(NAME q80_vhead_parity_a3b COMMAND q80_vhead_parity 20000 3 --a3b)   # the A3B head (n_in 2048)
add_executable(q6k_head_parity tests/models/qwen4exp/kernels/q6k_head_parity.cpp)
target_include_directories(q6k_head_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_head_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME q6k_head_parity COMMAND q6k_head_parity 20000 5)
add_executable(q6k_vhead_parity tests/models/qwen4exp/kernels/q6k_vhead_parity.cpp)
target_include_directories(q6k_vhead_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q6k_vhead_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME q6k_vhead_parity COMMAND q6k_vhead_parity 65536 5)

# KV streaming: streamed vs resident attention, bitwise (GPU, synthetic, no model).
add_executable(kv_stream_parity tests/models/qwen4exp/kernels/kv_stream_parity.cpp)
target_include_directories(kv_stream_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_stream_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME kv_stream_parity COMMAND kv_stream_parity)

# the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
add_executable(kv_hybrid_parity tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp)
target_include_directories(kv_hybrid_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_hybrid_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
# Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
add_executable(kv_q4_parity tests/models/qwen4exp/kernels/kv_q4_parity.cpp)
target_include_directories(kv_q4_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(kv_q4_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME kv_q4_parity COMMAND kv_q4_parity)
add_executable(cvec_parity tests/models/qwen4exp/kernels/cvec_parity.cpp)
target_include_directories(cvec_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(cvec_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME cvec_parity COMMAND cvec_parity)

# The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
# `--bench` adds previous/new timings on engine-like shapes.
add_executable(s2_expert_grouped_parity tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp)
target_include_directories(s2_expert_grouped_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(s2_expert_grouped_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
halo_gpu_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)
endif()

# working-set lock of a host region (CPU only).
add_executable(platform_memory_test tests/platform/memory_test.cpp)
target_link_libraries(platform_memory_test PRIVATE core ${_gpu_runtime_target})
halo_cpu_test(NAME platform_memory_test COMMAND platform_memory_test)

# A path carried as UTF-8 reaching the OS intact: the seam in both directions, and a long path. The program also runs
# itself as a child with a non-ASCII name as one argument, which is how a pack path typed by a user arrives.
add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
target_link_libraries(path_utf8_test PRIVATE platform)
halo_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
set_tests_properties(path_utf8_test PROPERTIES TIMEOUT 60)

# platform::MappedFile, file_size and pread_all on a scratch file (CPU only).
add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
target_link_libraries(mapped_file_test PRIVATE platform)
halo_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
set_tests_properties(mapped_file_test PROPERTIES TIMEOUT 60)
  add_executable(mapped_file_large_test tests/platform/mapped_file_large_test.cpp)
  target_link_libraries(mapped_file_large_test PRIVATE platform)
  halo_cpu_test(NAME mapped_file_large_test COMMAND mapped_file_large_test)
  set_tests_properties(mapped_file_large_test PROPERTIES TIMEOUT 60)

# the platform seams below the engine: thread placement and topology, the compiler helpers, large host regions, the
# piped child, the system questions, the dynamic loader and the file writes and directory calls (CPU only, both platforms).
foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test)
  add_executable(platform_${_t} tests/platform/${_t}.cpp)
  target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
  target_include_directories(platform_${_t} PRIVATE include)
  halo_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
  set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
endforeach()

# the engine's load lines condensed for halocline-bench: lines, throttling, terminal mode (CPU only)
add_executable(load_summary_test tests/program/load_summary_test.cpp)
target_link_libraries(load_summary_test PRIVATE engine_session warnings)
halo_cpu_test(NAME load_summary_test COMMAND load_summary_test)
set_tests_properties(load_summary_test PROPERTIES TIMEOUT 60)

# the engine as a child process: an error line in a healthy start does not fail it, an exit before READY does (CPU only)
add_executable(engine_session_test tests/program/engine_session_test.cpp)
target_link_libraries(engine_session_test PRIVATE engine_session warnings)
halo_cpu_test(NAME engine_session_test COMMAND engine_session_test)
set_tests_properties(engine_session_test PROPERTIES TIMEOUT 60)

# the engine log helper: the line each level renders (CPU only)
add_executable(log_test tests/core/log_test.cpp)
target_include_directories(log_test PRIVATE include)
target_link_libraries(log_test PRIVATE warnings)
halo_cpu_test(NAME log_test COMMAND log_test)
set_tests_properties(log_test PROPERTIES TIMEOUT 60)

# halocline-probe's report: rates block and layout (CPU only)
add_executable(probe_report_test tests/program/probe_report_test.cpp)
target_link_libraries(probe_report_test PRIVATE engine_session warnings)
halo_cpu_test(NAME probe_report_test COMMAND probe_report_test)
set_tests_properties(probe_report_test PROPERTIES TIMEOUT 60)

# the gpu setting: parsing, the card choice and the roles, over fake card tables (CPU only)
add_executable(gpu_select_test tests/program/gpu_select_test.cpp)
target_link_libraries(gpu_select_test PRIVATE engine_session warnings)
halo_cpu_test(NAME gpu_select_test COMMAND gpu_select_test)
set_tests_properties(gpu_select_test PROPERTIES TIMEOUT 60)
add_executable(ppl_gate_test tests/program/ppl_gate_test.cpp)
target_link_libraries(ppl_gate_test PRIVATE engine_session warnings)
halo_cpu_test(NAME ppl_gate_test COMMAND ppl_gate_test)
set_tests_properties(ppl_gate_test PROPERTIES TIMEOUT 60)
add_executable(prompt_chunks_test tests/program/prompt_chunks_test.cpp)
target_link_libraries(prompt_chunks_test PRIVATE engine_session warnings)
halo_cpu_test(NAME prompt_chunks_test COMMAND prompt_chunks_test)
set_tests_properties(prompt_chunks_test PROPERTIES TIMEOUT 60)

# halocline-probe's suggested values: the worker pick, the balance share and the suggestion lines (CPU only)
add_executable(probe_derive_test tests/program/probe_derive_test.cpp)
target_link_libraries(probe_derive_test PRIVATE engine_session warnings)
halo_cpu_test(NAME probe_derive_test COMMAND probe_derive_test)
set_tests_properties(probe_derive_test PROPERTIES TIMEOUT 60)

# the start-up picks for settings left out: the rules and the printed line (CPU only)
add_executable(image_loan_test tests/program/image_loan_test.cpp)
target_link_libraries(image_loan_test PRIVATE engine_session warnings)
halo_cpu_test(NAME image_loan_test COMMAND image_loan_test)
set_tests_properties(image_loan_test PROPERTIES TIMEOUT 60)
if(HALO_MODEL_QWEN4EXP)
# a prompt loan's table work: the re-lend split and the routed experts' trades, on a model of the cache (CPU only)
add_executable(loan_moves_test tests/program/loan_moves_test.cpp src/models/qwen4exp/serve/loan_moves.cpp)
target_include_directories(loan_moves_test PRIVATE include src/models/qwen4exp/serve)
target_link_libraries(loan_moves_test PRIVATE warnings)
halo_cpu_test(NAME loan_moves_test COMMAND loan_moves_test)
set_tests_properties(loan_moves_test PROPERTIES TIMEOUT 60)
# Adaptive ranking must never pair expert blobs with incompatible slot sizes.
add_executable(placement_rank_test tests/program/placement_rank_test.cpp)
target_include_directories(placement_rank_test PRIVATE src/models/qwen4exp/serve)
target_link_libraries(placement_rank_test PRIVATE warnings)
halo_cpu_test(NAME placement_rank_test COMMAND placement_rank_test)
set_tests_properties(placement_rank_test PROPERTIES TIMEOUT 60)
# The startup PCIe probe must set its share from a link it has driven, not from one that has been parked.
add_executable(pcie_probe_test tests/models/qwen4exp/load/pcie_probe_test.cpp)
target_include_directories(pcie_probe_test PRIVATE include)
target_link_libraries(pcie_probe_test PRIVATE warnings)
halo_cpu_test(NAME pcie_probe_test COMMAND pcie_probe_test)
set_tests_properties(pcie_probe_test PROPERTIES TIMEOUT 60)
endif()
# the rows a verify window keeps when it ends the reply or not (CPU only)
add_executable(reply_rows_test tests/program/reply_rows_test.cpp)
target_include_directories(reply_rows_test PRIVATE src/program/serve)
target_link_libraries(reply_rows_test PRIVATE warnings)
halo_cpu_test(NAME reply_rows_test COMMAND reply_rows_test)
set_tests_properties(reply_rows_test PROPERTIES TIMEOUT 60)
# a sent pick's log probability and the row's likeliest tokens (CPU only)
add_executable(logprobs_test tests/program/logprobs_test.cpp)
target_include_directories(logprobs_test PRIVATE src/program/serve include)
target_link_libraries(logprobs_test PRIVATE warnings)
halo_cpu_test(NAME logprobs_test COMMAND logprobs_test)
set_tests_properties(logprobs_test PROPERTIES TIMEOUT 60)
# the lines the server reads from the engine: the conversation cache's figures and the context-overflow ERR
add_executable(protocol_lines_test tests/program/protocol_lines_test.cpp)
target_include_directories(protocol_lines_test PRIVATE include)
target_link_libraries(protocol_lines_test PRIVATE warnings)
halo_cpu_test(NAME protocol_lines_test COMMAND protocol_lines_test)
set_tests_properties(protocol_lines_test PROPERTIES TIMEOUT 60)
# stdin framing and the dedicated tokenizer worker: reply/line order, STOP during tokenization, EOF and errors (CPU only)
add_executable(protocol_input_test tests/program/protocol_input_test.cpp)
target_include_directories(protocol_input_test PRIVATE include)
target_link_libraries(protocol_input_test PRIVATE serve_shared warnings Threads::Threads)
halo_cpu_test(NAME protocol_input_test COMMAND protocol_input_test)
set_tests_properties(protocol_input_test PROPERTIES TIMEOUT 60)
add_executable(auto_plan_test tests/program/auto_plan_test.cpp)
target_link_libraries(auto_plan_test PRIVATE engine_session warnings)
halo_cpu_test(NAME auto_plan_test COMMAND auto_plan_test)
set_tests_properties(auto_plan_test PROPERTIES TIMEOUT 60)

# the grammar engine: parse, accept/reject, UTF-8 across tokens, clone, lazy triggers and the vocabulary mask (CPU only)
add_executable(grammar_test tests/program/grammar_test.cpp)
target_link_libraries(grammar_test PRIVATE grammar warnings)
halo_cpu_test(NAME grammar_test COMMAND grammar_test)
set_tests_properties(grammar_test PROPERTIES TIMEOUT 120)

# the pack vocabulary reader and the per-request window check (CPU only)
add_executable(grammar_guard_test tests/program/grammar_guard_test.cpp)
target_link_libraries(grammar_guard_test PRIVATE grammar warnings)
halo_cpu_test(NAME grammar_guard_test COMMAND grammar_guard_test)
set_tests_properties(grammar_guard_test PROPERTIES TIMEOUT 120)

# schema-to-grammar and the tool-call grammar (CPU only)
add_executable(grammar_schema_test tests/program/grammar_schema_test.cpp)
target_link_libraries(grammar_schema_test PRIVATE grammar warnings)
halo_cpu_test(NAME grammar_schema_test COMMAND grammar_schema_test)
set_tests_properties(grammar_schema_test PROPERTIES TIMEOUT 120)

# llama.cpp's own grammar tests (parser, accept/reject, state, schema-to-grammar) run against the grammar library (CPU only)
foreach(_t grammar_llama_parser_test grammar_llama_state_test grammar_llama_accept_test grammar_llama_schema_test)
  add_executable(${_t} tests/program/${_t}.cpp)
  target_link_libraries(${_t} PRIVATE grammar warnings)
  halo_cpu_test(NAME ${_t} COMMAND ${_t})
  set_tests_properties(${_t} PROPERTIES TIMEOUT 300)
endforeach()
target_include_directories(grammar_llama_schema_test PRIVATE src/program/grammar)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
  target_link_libraries(pinned_shared_test PRIVATE core ${_gpu_runtime_target})
  halo_cpu_test(NAME pinned_shared_test COMMAND pinned_shared_test)
endif()

add_executable(ram_load_test tests/core/ram_load_test.cpp)
target_link_libraries(ram_load_test PRIVATE core ${_gpu_runtime_target})
halo_cpu_test(NAME ram_load_test COMMAND ram_load_test)
add_executable(device_memory_test tests/core/device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE core ${_gpu_runtime_target})
halo_gpu_test(NAME device_memory_test COMMAND device_memory_test)
set_tests_properties(device_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(shipped_profiles_test tests/core/shipped_profiles_test.cpp)
target_link_libraries(shipped_profiles_test PRIVATE platform)
target_include_directories(shipped_profiles_test PRIVATE include)
halo_cpu_test(NAME shipped_profiles_test COMMAND shipped_profiles_test)

if(HALO_MODEL_QWEN4EXP)
# the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
target_include_directories(ple_reader_test PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_reader_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
halo_gpu_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
endif()

# The GPU test runs ON THE TARGET PC. `--selftest` allocates
# and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
# which is correct: an engine that targets one GPU should not report a pass for having no GPU.
halo_gpu_test(NAME cuda_device_selftest COMMAND halocline-device --selftest)
endif()

# ---- kernels_cpu ----
#
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
if(BUILD_TESTING)
  add_executable(suffix_drafter_test tests/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE spec)
  halo_cpu_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test tests/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE spec)
  halo_cpu_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test tests/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE spec)
  halo_cpu_test(NAME draft_policy_test COMMAND draft_policy_test)
endif()
if(BUILD_TESTING)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test tests/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  halo_cpu_test(NAME conv_cache_test COMMAND conv_cache_test)
  # a held conversation met against a prompt, the model's own pieces standing for the same bytes (header-only, CPU)
  add_executable(prefix_anchor_test tests/program/prefix_anchor_test.cpp)
  target_include_directories(prefix_anchor_test PRIVATE src)
  target_link_libraries(prefix_anchor_test PRIVATE warnings)
  halo_cpu_test(NAME prefix_anchor_test COMMAND prefix_anchor_test)
  add_executable(prompt_match_test tests/program/prompt_match_test.cpp)
  target_include_directories(prompt_match_test PRIVATE src ${_gpu_include_directories})
  target_link_libraries(prompt_match_test PRIVATE warnings serve_shared)
  halo_cpu_test(NAME prompt_match_test COMMAND prompt_match_test)
  # where a prompt read from token 0 places the chain's root: the system prompt's end, never the reply's header (CPU)
  add_executable(prompt_parts_test tests/program/prompt_parts_test.cpp)
  target_include_directories(prompt_parts_test PRIVATE src)
  target_link_libraries(prompt_parts_test PRIVATE warnings)
  halo_cpu_test(NAME prompt_parts_test COMMAND prompt_parts_test)
  # a round's windows over a batch's rows: each slot's share and the first-fit groups (header-only, CPU)
  add_executable(batch_plan_test tests/program/batch_plan_test.cpp)
  target_include_directories(batch_plan_test PRIVATE src)
  target_link_libraries(batch_plan_test PRIVATE warnings)
  halo_cpu_test(NAME batch_plan_test COMMAND batch_plan_test)
  if(Python3_Interpreter_FOUND)
    halo_cpu_test(NAME batch_draft_budget_test
      COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_draft_budget_test.py ${CMAKE_CXX_COMPILER})
    set_tests_properties(batch_draft_budget_test PROPERTIES TIMEOUT 60)
  endif()
  # which part of a held DeepSeek sequence the next prompt keeps (header-only, CPU)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test tests/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  halo_cpu_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the q4_0 KV block's rule and its eight-code reader, the quantizer the sparse and the dense 4-bit caches share
  # (header-only, CPU)
  add_executable(kv_q4_layout_test tests/kernels/kv_q4_layout_test.cpp)
  target_include_directories(kv_q4_layout_test PRIVATE include)
  halo_cpu_test(NAME kv_q4_layout_test COMMAND kv_q4_layout_test)
  # the dense planner's KV cell bytes and the 262K totals the engine printed, and D8's 184,320-cell K8V4 check
  # (host arithmetic; it links the planner, no device call is made)
  add_executable(dense_kv_planner_test tests/kernels/dense_kv_planner_test.cpp)
  target_link_libraries(dense_kv_planner_test PRIVATE dense ${_gpu_runtime_target})
  halo_cpu_test(NAME dense_kv_planner_test COMMAND dense_kv_planner_test)
endif()

add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ---- ggml, extracted ----
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/iq_avx512_vnni.cpp
                                         src/kernels/cpu/kq_avx2.cpp
                                         src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it)
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
# The same IQ4_NL rows using EVEX VNNI on CPUs without the separate AVX-VNNI feature.
set_source_files_properties(src/kernels/cpu/iq_avx512_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the router lookahead's AVX1 dot (called behind cpu_avx1_ok)
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BUILD_TESTING)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity tests/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
  halo_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)
endif()
# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
add_library(mmq STATIC src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  target_sources(mmq PRIVATE src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(mmq PUBLIC ggml_quants ${_gpu_runtime_target})
if(HALO_MODEL_QWEN4EXP)
target_link_libraries(model_qwen4exp_prefill PUBLIC mmq)
# the FP4 block-scaled tensor-core products (need the a-variant of the architecture)
# the fused prompt experts: on the MMQ device code, with its flags
add_library(model_qwen4exp_moe_fused STATIC src/models/qwen4exp/prefill/moe_fused.cu src/models/qwen4exp/prefill/moe_fused_iq.cu)
target_include_directories(model_qwen4exp_moe_fused PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(model_qwen4exp_moe_fused PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(model_qwen4exp_moe_fused PUBLIC mmq ${_gpu_runtime_target})
target_link_libraries(model_qwen4exp_prefill PUBLIC model_qwen4exp_moe_fused)
endif()
# a prompt chunk's products against FP8 E4M3 weights on the FP8 tensor cores (W8A8)
add_library(prefill_fp8 STATIC src/prefill/fp8_gemm.cu)
set_target_properties(prefill_fp8 PROPERTIES CUDA_ARCHITECTURES "${HALO_CUDA_ARCHS_A}")   # the block-scaled mma (8.9: f16 on the decoded codes)
target_include_directories(prefill_fp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  # the quantizer and product against CPU references, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp8_gemm_test tests/kernels/fp8_gemm_test.cpp)
  target_link_libraries(fp8_gemm_test PRIVATE prefill_fp8 ${_gpu_runtime_target})
  halo_gpu_test(NAME fp8_gemm_test COMMAND fp8_gemm_test)
  set_tests_properties(fp8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the producers that round their rows to E4M3 for an F8 output projection: bitwise quantize's
  add_executable(e4m3_producers_test tests/kernels/e4m3_producers_test.cpp)
  target_link_libraries(e4m3_producers_test PRIVATE prefill_fp8 kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME e4m3_producers_test COMMAND e4m3_producers_test)
  set_tests_properties(e4m3_producers_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the prompt chunk's BF16 entry points against the FP32 kernels on the widened values
  add_executable(bf16_chunk_test tests/kernels/bf16_chunk_test.cpp)
  target_link_libraries(bf16_chunk_test PRIVATE prefill_fp8 prefill_fp4_dense kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME bf16_chunk_test COMMAND bf16_chunk_test)
  set_tests_properties(bf16_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions; on 8.9
# through a byte permute, narrow_bf16.cuh)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES "${HALO_CUDA_ARCHS_A}")
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
# The dense W4A4 product has an Ada kernel (f16 mma on the decoded codes). Flash-Next reads its prompt experts through
# MMQ (the MoE experts' sm_120a FP4 kernels were removed).
add_library(prefill_fp4_dense STATIC src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4_dense PROPERTIES CUDA_ARCHITECTURES "${HALO_CUDA_ARCHS_A}")
target_include_directories(prefill_fp4_dense PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4_dense PUBLIC ${_gpu_runtime_target})
if(BUILD_TESTING)
  if(HALO_MODEL_QWEN4EXP)
  # the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
  add_executable(prefill_fused_moe_test tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp)
  target_link_libraries(prefill_fused_moe_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
  set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
  add_executable(prefill_fused_iq_test tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp)
  target_link_libraries(prefill_fused_iq_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
  set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  if(HALO_MODEL_QWEN4EXP)
  # the prompt path's routed-entry histogram against a host count
  add_executable(prefill_route_count_test tests/models/qwen4exp/prefill/prefill_route_count_test.cpp)
  target_link_libraries(prefill_route_count_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_route_count_test COMMAND prefill_route_count_test)
  set_tests_properties(prefill_route_count_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt path's buffer layout against its sizing (no device memory), once per expert layout
  add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
  target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  foreach(_mode nvfp4 mixed kquant q2)
    halo_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
    set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  # MMQ for the K-quant experts against the FP16 dequant + cuBLAS path and a double-precision reference (--bench: timings)
  add_executable(prefill_mmq_iq1s_test tests/cuda/prefill_mmq_iq1s_test.cpp)
  target_link_libraries(prefill_mmq_iq1s_test PRIVATE model_qwen4exp_prefill mmq kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_mmq_iq1s_test COMMAND prefill_mmq_iq1s_test)
  set_tests_properties(prefill_mmq_iq1s_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(prefill_mmq_kq_test tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp)
  target_link_libraries(prefill_mmq_kq_test PRIVATE model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_mmq_kq_test COMMAND prefill_mmq_kq_test)
  set_tests_properties(prefill_mmq_kq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
  # microbench line
  add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
  target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
  set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  halo_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(HALO_MODEL_QWEN4EXP)
if(BUILD_TESTING)
  # the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
  add_executable(prefill_hc_up_mix_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp)
  target_link_libraries(prefill_hc_up_mix_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME prefill_hc_up_mix_test COMMAND prefill_hc_up_mix_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the dense W4A4 product (TMA on 12.0, the f16 kernel on 8.9) against a double reference, rows bitwise at any chunk
  # length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4_dense kernels ${_gpu_runtime_target})
  halo_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES "${HALO_CUDA_ARCHS_A}")
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  halo_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
endif()
if(BUILD_TESTING)
  add_executable(native_expert_parity tests/kernels/native_expert_parity.cpp)
  target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
  target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  # IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
  add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
  target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(iq1s_parity PRIVATE HALO_IQ1S_GPU)
  target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  halo_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
  set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
  halo_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
  if(HALO_MODEL_QWEN4EXP)
  # DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
  add_executable(dec_moe_parity tests/models/qwen4exp/kernels/dec_moe_parity.cpp)
  target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ${_gpu_runtime_target})
  halo_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
  halo_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic experts at the real geometry (K-quant gate/up with Q5_1 / Q8_0 down, i-quant gate/up with Q5_0 down)
  halo_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)   # synthetic Q8_0 experts at the Qwen4-35B-A3B geometry (n_ff 512)
  halo_cpu_test(NAME dec_moe_coverage_a3b COMMAND dec_moe_parity --a3b --coverage-only)   # the A3B coverage and refusals, on the host
  endif()
  # native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
  # reference, GPU dequantizers against to_float.
  foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    halo_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    halo_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
  endforeach()
  halo_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
  # the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
  halo_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
  # the BF16 token embedding gathered and dequantized bit for bit
  halo_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
  # the Q6_K token embedding dequantized against ggml's reference
  halo_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
  # the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
  halo_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
  # NVFP4 on the CPU tier: AVX2/AVX-512 dots vs plain C, the expert with its tail scales vs a double reference
  halo_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4)
  set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)
endif()
# real-weight checks: test programs, not part of a release
if(BUILD_TESTING)
  if(HALO_MODEL_QWEN4EXP)
  add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
  target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
  # a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent field-by-field decode (host, synthetic, no model)
  add_executable(ple_bf16_parity tests/kernels/ple_bf16_parity.cpp)
  target_include_directories(ple_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_bf16_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  halo_cpu_test(NAME ple_bf16_parity COMMAND ple_bf16_parity)
  endif()
  add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
  target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(q5_projection_parity PRIVATE kernels artifact ggml_quants ${_gpu_runtime_target})
endif()

if(BUILD_TESTING)
  # the cgroup quota files and the Linux affinity backend's headers
    add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
    target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
    halo_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
    halo_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the full model; run it by hand)
  add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
  target_link_libraries(dequant_bf16_test PRIVATE kernels artifact ${_gpu_runtime_target})

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
  target_link_libraries(avx_bench PRIVATE kernels_cpu)

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  halo_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  halo_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  halo_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test tests/kernels/cpu/iq_avx2_test.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  halo_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  add_executable(iq4nl_evex_test tests/kernels/cpu/iq4nl_evex_test.cpp)
  target_link_libraries(iq4nl_evex_test PRIVATE kernels_cpu platform)
  halo_cpu_test(NAME iq4nl_evex_test COMMAND iq4nl_evex_test)
  set_tests_properties(iq4nl_evex_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  halo_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile's Linux backend (O_DIRECT reads)
  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE HALO_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    halo_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()

# ---- install: `cmake --install build --prefix P` gives P/bin/halocline (and its siblings) and P/lib/halocline with
# the server, the Python tools it runs, the expert profiles and bench fixtures; install_root() finds lib/halocline from
# bin/. No CUDA libraries and no Python environment are installed (docs/building.md, "Installing").
include(GNUInstallDirs)
set(HALO_INSTALL_LIB "lib/halocline")   # fixed, not CMAKE_INSTALL_LIBDIR (lib64 on some distros): install_root() looks for lib/halocline
install(TARGETS halocline halocline-bench halocline-probe halocline-vision halocline-device RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY serve DESTINATION ${HALO_INSTALL_LIB}
        PATTERN "__pycache__" EXCLUDE PATTERN "tests" EXCLUDE PATTERN "*.pyc" EXCLUDE)
install(DIRECTORY data/profiles data/bench DESTINATION ${HALO_INSTALL_LIB}/data)
install(FILES tools/tokenizer.py tools/model_file.py DESTINATION ${HALO_INSTALL_LIB}/tools)
install(FILES tools/migrations/config_v1_to_v2.py DESTINATION ${HALO_INSTALL_LIB}/tools/migrations)
install(FILES requirements.txt DESTINATION ${HALO_INSTALL_LIB})
install(FILES LICENSE THIRD_PARTY_LICENSES README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
