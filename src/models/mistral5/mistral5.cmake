# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the indexer's block-scaled mma
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/experts.cpp src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_batch.cpp src/models/mistral5/session_state.cpp
  src/models/mistral5/session_prompt.cpp
  src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer spec engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu prefill_mxfp8 core vision_core cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp)
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_sdsa_parity src/models/mistral5/kernels/sdsa_parity.cpp)
  target_include_directories(mistral5_sdsa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_sdsa_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_vision_parity src/models/mistral5/vision_parity.cpp)
  target_link_libraries(mistral5_vision_parity PRIVATE model_mistral5)
  # a prompt read beside its conversation, on a small pack of random weights written to the build directory
  add_executable(mistral5_session_test tests/models/mistral5/session_test.cpp)
  target_include_directories(mistral5_session_test PRIVATE tests ${_gpu_include_directories})
  target_compile_definitions(mistral5_session_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(mistral5_session_test PRIVATE model_mistral5 kernels_cpu ggml_quants model_file)
  basalt_embed_manifest(mistral5_session_test)
  basalt_gpu_test(NAME mistral5_session_test COMMAND mistral5_session_test)
  set_tests_properties(mistral5_session_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
