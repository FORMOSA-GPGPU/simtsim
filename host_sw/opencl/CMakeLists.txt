set(CMAKE_BUILD_RPATH "${SIMTSIM_POCL_ROOT}/lib")
set(CMAKE_INSTALL_RPATH "${SIMTSIM_POCL_ROOT}/lib")

if(USE_HOST_CL)
  add_compile_definitions(USE_HOST_CL)
endif()

function(register_test target)
  set(config_specs
      "test|" "aot_test|aot" "aotsimd_test|aot,simd"
      "aotsimdmt2_test|aot,simd,mt2" "cuda_test|cuda" "aotcuda_test|aot,cuda"
  )

  foreach(config_spec IN LISTS config_specs)
    string(REPLACE "|" ";" config_parts "${config_spec}")
    list(GET config_parts 0 test_suffix)
    list(GET config_parts 1 simtsim_config)

    set(test_name "${target}_${test_suffix}")

    add_test(NAME ${test_name} COMMAND ${target} ${ARGN})
    set_tests_properties(
      ${test_name} PROPERTIES ENVIRONMENT "SIMTSIM_CONFIG=${simtsim_config}"
    )
  endforeach()
endfunction()

add_subdirectory(founding)
add_subdirectory(rodinia)
add_subdirectory(gemma)
