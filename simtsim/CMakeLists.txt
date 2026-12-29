option(USCSIM_DEBUG_LOG "Enable uscsim execution log" OFF)
option(SIMTSIM_TRACE "Enable instruction trace collection" OFF)

set(SIMTSIM_WARP_SIZE
    4
    CACHE STRING "SIMT warp size (4, 8, 16, 32, 64)"
)
set_property(CACHE SIMTSIM_WARP_SIZE PROPERTY STRINGS 4 8 16 32 64)
if(NOT SIMTSIM_WARP_SIZE MATCHES "^(4|8|16|32|64)$")
  message(FATAL_ERROR "SIMTSIM_WARP_SIZE must be 4, 8, 16, 32 or 64")
endif()

add_library(
  uscsim_cu STATIC
  cuda/ccbind.cu
  cuda/instr.cu
  cuda/decode.cu
  cuda/execute.cu
  cuda/simt.cu
  cuda/init_wginfo.cu
  cuda/gfx_raster.cu
)

target_include_directories(
  uscsim_cu
  PRIVATE "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core"
)

target_compile_options(
  uscsim_cu
  PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
          # Add this flag explicitly as cmake didn't pass this flag when
          # CUDA_SEPARATE_COMPILATION is ON
          $<$<COMPILE_LANGUAGE:CUDA>:-rdc=true>
          $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:--device-debug>
)

set_target_properties(
  uscsim_cu
  PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             CUDA_SEPARATE_COMPILATION ON
             CUDA_RESOLVE_DEVICE_SYMBOLS ON
             POSITION_INDEPENDENT_CODE ON
)

set(USCSIM_SOURCES
    cbind.cc
    sim_device.cc
    aot/aot_helper_registry.cc
    aot/riscv_aot.cc
    core/decode.cc
    core/execute.cc
    core/instr.cc
    core/simt.cc
    core/trace.cc
    core/program.cc
    core/uscsim.cc
    debug/rsp_stub.cc
    gfx/bin_raster_sim.cc
    gfx/pix_raster_sim.cc
    gfx/render_output_sim.cc
    gfx/util.cc
    gfx/gfxemu.cc
    gfx/texture_sim.cc
    gfx/bin_raster_tester.cc
    gfx/pix_raster_tester.cc
    gfx/render_output_tester.cc
    gfx/texture_tester.cc
)

set(FILES_EMBEDDED_CU core/types.h cuda/thread_context.h cuda/aot_sim.cu
                      cuda/aot_gfx.cu
)

set(EMBEDDED_CU_HEADERS "")

foreach(FILE IN LISTS FILES_EMBEDDED_CU)
  get_filename_component(FILE_NAME ${FILE} NAME)
  get_filename_component(FILE_DIR ${FILE} DIRECTORY)
  set(OUTPUT_HEADER "${CMAKE_CURRENT_BINARY_DIR}/embedded_${FILE_NAME}.h")
  add_custom_command(
    OUTPUT ${OUTPUT_HEADER}
    COMMAND xxd -i ${FILE_NAME} > ${OUTPUT_HEADER}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${FILE}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${FILE_DIR}"
    COMMENT "Embedding ${FILE_NAME} via xxd..."
    VERBATIM
  )
  list(APPEND EMBEDDED_CU_HEADERS ${OUTPUT_HEADER})
endforeach()
list(APPEND USCSIM_SOURCES ${EMBEDDED_CU_HEADERS})

if(SIMTSIM_WARP_SIZE EQUAL 4)
  list(APPEND USCSIM_SOURCES real.cc)
endif()

if(HOST_HAS_AVX512_SIMD)
  list(APPEND USCSIM_SOURCES core/execute_simd.cc aot/riscv_aot_simd.cc)

  add_executable(aot_simd_dump aot/aot_simd_dump.cc)
  target_link_libraries(aot_simd_dump PRIVATE simtsim)
endif()
if(HOST_HAS_CUDA)
  list(APPEND USCSIM_SOURCES core/uscsim_cu.cc core/nvptx_compiler.cc aot/riscv_aot_cuda.cc)
endif()

add_library(
  simtsim STATIC
  ${USCSIM_SOURCES}
)

if(HOST_HAS_CUDA)
  target_compile_definitions(
    simtsim
    PUBLIC SIMTSIM_CUDA
    PRIVATE SIMTSIM_CUDA_ARCH="${CMAKE_CUDA_ARCHITECTURES}"
  )
endif()

target_compile_definitions(
  simtsim
  PUBLIC SIMTSIM_WARP_SIZE=${SIMTSIM_WARP_SIZE}
)
target_compile_definitions(
  uscsim_cu
  PRIVATE SIMTSIM_WARP_SIZE=${SIMTSIM_WARP_SIZE}
)

target_include_directories(
  simtsim
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/core>
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/aot>
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/debug>
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/gfx>
  PUBLIC $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/simtsim>
  PUBLIC $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/elfio>
  PUBLIC
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/thread-pool>
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
)

# Because we are using nix llvm, cmake detects that llvm incdirs were in the
# path already, It removes `-I` flags for llvm which causes clangd to miss the
# llvm headers. We force add the inc dirs by explicitly specifying the `-I` flag
# again.
foreach(DIR IN LISTS LLVM_INCLUDE_DIRS)
  target_compile_options(simtsim PUBLIC "-I${DIR}")
endforeach()

# Same method applied to CUDA. `CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES` will use
# `nvcc` include path, which does not include `cuda_runtime.h` for clangd. Force
# the path to `cuda-merged` that includes all headers.
if(DEFINED ENV{CUDA_PATH})
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES "$ENV{CUDA_PATH}/include")
endif()
foreach(DIR IN LISTS CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES)
  target_compile_options(simtsim PUBLIC "-I${DIR}")
endforeach()

target_compile_options(
  simtsim
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

target_compile_definitions(
  simtsim
  PRIVATE ${LLVM_DEFINITIONS}
)

target_link_options(
  simtsim PUBLIC "-rdynamic"
)

target_link_libraries(
  simtsim
  PRIVATE uscsim_cu
  PRIVATE softfloat::softfloat
  PUBLIC fmt::fmt
  PUBLIC $<BUILD_INTERFACE:elfio::elfio>
  PRIVATE $<BUILD_INTERFACE:glm::glm>
  PRIVATE ${llvm_libs}
  PRIVATE "-Wl,--whole-archive"
  PRIVATE aot_softfloat_helper
  PRIVATE "-Wl,--no-whole-archive"
  PUBLIC $<BUILD_INTERFACE:thread-pool>
  PRIVATE CUDA::cudart
  PRIVATE CUDA::nvrtc
  PRIVATE CUDA::cuda_driver
  PRIVATE CUDA::cudadevrt
)

target_compile_options(
  simtsim
  PRIVATE -ggdb3 -fPIC $<$<CONFIG:Debug>:-O0>
          $<$<BOOL:${USCSIM_DEBUG_LOG}>:-DDEBUG_LOG>
          $<$<BOOL:${SIMTSIM_TRACE}>:-DSIMTSIM_TRACE>
  PUBLIC -Wno-ignored-attributes
)

if(HOST_HAS_AVX512_SIMD)
  target_compile_options(
    simtsim
    PRIVATE -mavx512f
    PRIVATE -mavx512vl
    PRIVATE -mavx512dq
  )
  target_compile_definitions(simtsim PUBLIC USCSIM_SIMD)
endif()

# fixes clangd -fmodules unknown option error
set_target_properties(
  simtsim PROPERTIES CXX_STANDARD 20 CXX_SCAN_FOR_MODULES OFF
)

add_library(
  aot_softfloat_helper STATIC
  aot/aot_softfloat_helper.cc
)

target_include_directories(
  aot_softfloat_helper
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(
  aot_softfloat_helper
  PRIVATE softfloat::softfloat
)

target_compile_options(
  aot_softfloat_helper
  PRIVATE -ggdb3 -fPIC $<$<CONFIG:Debug>:-O0>
)

set_target_properties(
  aot_softfloat_helper PROPERTIES CXX_STANDARD 20 CXX_SCAN_FOR_MODULES OFF
)

include(GNUInstallDirs)

# Library installation
install(
  TARGETS simtsim uscsim_cu aot_softfloat_helper
  EXPORT SimtsimTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# header installation
install(
  DIRECTORY ./
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "*.cuh"
)

install(
  EXPORT SimtsimTargets
  FILE SimtsimTargets.cmake
  NAMESPACE simtsim::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "SimtsimConfigVersion.cmake"
  VERSION 1.0.0
  COMPATIBILITY SameMajorVersion
)

# Export static lib deps with per-dep namespaces so their target names in
# SimtsimTargets.cmake resolve automatically (e.g. softfloat ->
# softfloat::softfloat).
install(
  TARGETS softfloat
  EXPORT SoftfloatTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(
  EXPORT SoftfloatTargets
  FILE SoftfloatTargets.cmake
  NAMESPACE softfloat::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)

install(
  TARGETS fmt
  EXPORT FmtTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(
  EXPORT FmtTargets
  FILE FmtTargets.cmake
  NAMESPACE fmt::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/third-party/elfio/elfio"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/elfio
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/third-party/glm/glm"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/glm
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/third-party/thread-pool/include/"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/thread-pool
)

install(DIRECTORY "${CMAKE_SOURCE_DIR}/third-party/stb/"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simtsim-deps/stb
)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/SimtsimConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/SimtsimConfig.cmake" @ONLY
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SimtsimConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/SimtsimConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simtsim
)
