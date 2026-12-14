include(GNUInstallDirs)
include(CTest)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(DEFINED SIMTSIM_WARP_SIZE AND NOT SIMTSIM_WARP_SIZE STREQUAL "4")
  message(FATAL_ERROR "The scalar CPU AOT library requires SIMTSIM_WARP_SIZE=4")
endif()

find_package(
  LLVM 20.1 REQUIRED CONFIG HINTS "${FORMOSA_LLVM_ROOT}/lib/cmake/llvm"
)
llvm_map_components_to_libnames(
  real_llvm_libs
  native
  orcjit
  passes
  analysis
  core
  support
  targetparser
)

set(BUILD_SHARED_LIBS OFF) # Bundle fmt in the installed library.
add_subdirectory(third-party/fmt EXCLUDE_FROM_ALL)
set_target_properties(fmt PROPERTIES POSITION_INDEPENDENT_CODE ON)
include(third-party/softfloat.cmake)

add_library(
  real SHARED
  simtsim/real.cc
  simtsim/aot/aot_helper_registry.cc
  simtsim/aot/aot_softfloat_helper.cc
  simtsim/aot/riscv_aot.cc
  simtsim/core/decode.cc
  simtsim/core/instr.cc
  simtsim/core/simt.cc
  simtsim/core/trace.cc
)
add_library(
  simtsim::real ALIAS real
)
set_target_properties(
  real PROPERTIES OUTPUT_NAME simtsim_real INSTALL_RPATH_USE_LINK_PATH TRUE
)
target_compile_features(real PRIVATE cxx_std_20)
target_include_directories(
  real
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
         "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE simtsim simtsim/core simtsim/aot ${LLVM_INCLUDE_DIRS}
)
target_link_libraries(
  real
  PRIVATE fmt::fmt softfloat::softfloat ${real_llvm_libs}
)
option(SIMTSIM_REAL_CUDA "Enable CUDA AOT in the REAL library" OFF)
if(SIMTSIM_REAL_CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_program(XXD xxd REQUIRED)
  llvm_map_components_to_libnames(real_cuda_libs NVPTX mc)
  add_custom_command(
    OUTPUT real_ptx.h
    COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} --ptx -rdc=true -arch=compute_75
            -std=c++17 -I${CMAKE_CURRENT_SOURCE_DIR}/simtsim
            -I${CMAKE_CURRENT_SOURCE_DIR}/simtsim/core
            ${CMAKE_CURRENT_SOURCE_DIR}/simtsim/cuda/real.cu -o real.ptx
    COMMAND ${XXD} -i real.ptx real_ptx.h
    DEPENDS simtsim/cuda/real.cu simtsim/cuda/aot_sim.cu simtsim/real_cuda.h
            simtsim/real.h simtsim/core/types.h
    VERBATIM
  )
  target_sources(real PRIVATE simtsim/real_cuda.cc simtsim/core/nvptx_compiler.cc simtsim/aot/riscv_aot_cuda.cc
                              real_ptx.h)
  target_compile_definitions(real PRIVATE SIMTSIM_REAL_CUDA)
  target_include_directories(real PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(real PRIVATE CUDA::cuda_driver ${real_cuda_libs})
endif()

set(real_exports "${CMAKE_CURRENT_LIST_DIR}/Real.map")
set_property(
  TARGET real
  APPEND
  PROPERTY LINK_DEPENDS "${real_exports}"
)
target_link_options(
  real PRIVATE "LINKER:-z,defs" "LINKER:--version-script,${real_exports}"
)

install(
  TARGETS real
  EXPORT SimtsimTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES simtsim/real.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim)
install(
  EXPORT SimtsimTargets
  FILE SimtsimConfig.cmake
  NAMESPACE simtsim::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)

if(BUILD_TESTING)
  add_subdirectory(test/unit)
endif()
