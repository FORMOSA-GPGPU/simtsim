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
  cpu_aot_llvm_libs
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
  cpu_aot SHARED
  simtsim/cpu_aot.cc
  simtsim/aot/aot_helper_registry.cc
  simtsim/aot/aot_softfloat_helper.cc
  simtsim/aot/riscv_aot.cc
  simtsim/core/decode.cc
  simtsim/core/instr.cc
  simtsim/core/simt.cc
  simtsim/core/trace.cc
)
add_library(
  simtsim::cpu_aot ALIAS cpu_aot
)
set_target_properties(
  cpu_aot PROPERTIES OUTPUT_NAME simtsim_cpu_aot INSTALL_RPATH_USE_LINK_PATH
                                                 TRUE
)
target_compile_features(cpu_aot PRIVATE cxx_std_20)
target_include_directories(
  cpu_aot
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
         "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE simtsim simtsim/core simtsim/aot ${LLVM_INCLUDE_DIRS}
)
target_link_libraries(
  cpu_aot
  PRIVATE fmt::fmt softfloat::softfloat ${cpu_aot_llvm_libs}
)
set(cpu_aot_exports "${CMAKE_CURRENT_LIST_DIR}/CpuAot.map")
set_property(
  TARGET cpu_aot
  APPEND
  PROPERTY LINK_DEPENDS "${cpu_aot_exports}"
)
target_link_options(
  cpu_aot PRIVATE "LINKER:-z,defs" "LINKER:--version-script,${cpu_aot_exports}"
)

install(
  TARGETS cpu_aot
  EXPORT SimtsimTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES simtsim/cpu_aot.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim)
install(
  EXPORT SimtsimTargets
  FILE SimtsimConfig.cmake
  NAMESPACE simtsim::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)

if(BUILD_TESTING)
  add_executable(cpu_aot_test test/unit/cpu_aot_test.cc)
  target_compile_features(cpu_aot_test PRIVATE cxx_std_20)
  target_link_libraries(cpu_aot_test PRIVATE simtsim::cpu_aot)
  add_test(NAME cpu_aot COMMAND cpu_aot_test)
endif()
