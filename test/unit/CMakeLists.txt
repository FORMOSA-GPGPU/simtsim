function(add_catch_unit_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE simtsim Catch2::Catch2WithMain)
endfunction()

function(add_standalone_unit_test name source library)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE ${library})
endfunction()

if(SIMTSIM_REAL_ONLY)
  find_package(Threads REQUIRED)
  add_standalone_unit_test(real_test real_test.cc simtsim::real)
  target_link_libraries(real_test PRIVATE Threads::Threads)
  target_compile_features(real_test PRIVATE cxx_std_20)
  add_test(NAME real COMMAND real_test)
  set_tests_properties(real PROPERTIES TIMEOUT 60 ENVIRONMENT "SIMTSIM_CONFIG=aot")
  if(SIMTSIM_REAL_CUDA)
    add_test(NAME real_cuda COMMAND real_test)
    set_tests_properties(real_cuda PROPERTIES TIMEOUT 60 ENVIRONMENT "SIMTSIM_CONFIG=aot,cuda")
  endif()
  return()
endif()

# The scalar AOT, SIMD interpreter, CUDA interpreter and gfx paths are warp=4
# only; their tests are gated on the configured warp size
if(SIMTSIM_WARP_SIZE EQUAL 4)
  add_catch_unit_test(aot_inst_test aot_inst_test.cc)
  add_test(NAME aot_inst_test COMMAND aot_inst_test)

  add_catch_unit_test(render_output_test render_output_test.cc)
  add_test(NAME render_output_test COMMAND render_output_test)
endif()

if(HOST_HAS_AVX512_SIMD)
  if(SIMTSIM_WARP_SIZE EQUAL 4)
    add_catch_unit_test(simd_inst_test simd_inst_test.cc)
    target_compile_options(
      simd_inst_test PRIVATE -mavx512f -mavx512vl -mavx512dq
    )
    add_test(NAME simd_inst_test COMMAND simd_inst_test)
  endif()

  add_catch_unit_test(aot_simd_inst_test aot_simd_inst_test.cc)
  target_compile_options(
    aot_simd_inst_test PRIVATE -mavx512f -mavx512vl -mavx512dq
  )
  add_test(NAME aot_simd_inst_test COMMAND aot_simd_inst_test)
endif()

if(HOST_HAS_CUDA)
  if(SIMTSIM_WARP_SIZE EQUAL 4)
    add_standalone_unit_test(cuda_inst_test cuda_inst_test.cu simtsim)
    target_sources(
      cuda_inst_test
      PRIVATE "${PROJECT_SOURCE_DIR}/simtsim/cuda/instr.cu"
              "${PROJECT_SOURCE_DIR}/simtsim/cuda/decode.cu"
              "${PROJECT_SOURCE_DIR}/simtsim/cuda/execute.cu"
    )
    target_link_libraries(cuda_inst_test PRIVATE CUDA::cudart)
    target_compile_options(
      cuda_inst_test
      PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
    )
    set_target_properties(
      cuda_inst_test
      PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
                 CUDA_STANDARD 17
                 CUDA_STANDARD_REQUIRED ON
                 CUDA_SEPARABLE_COMPILATION ON
                 CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    add_test(NAME cuda_inst_test COMMAND cuda_inst_test)
  endif()

  add_standalone_unit_test(aot_cuda_inst_test aot_cuda_inst_test.cc simtsim)
  target_link_libraries(aot_cuda_inst_test PRIVATE CUDA::cuda_driver)
  add_test(NAME aot_cuda_inst_test COMMAND aot_cuda_inst_test)
endif()
