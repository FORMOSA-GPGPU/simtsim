cmake_minimum_required(VERSION 3.20)

# CUDA ports of the taco_bench workloads, run on GPUOcelot as the external
# simulator baseline. This tree is built inside the gpuocelot container, not by
# the top level simtsim build: it needs an nvcc old enough to emit compute_35
# PTX, which is the newest target Ocelot's PTX parser accepts.
project(ocelot_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 35-virtual embeds PTX only, with no cubin for a device we never touch.
set(CMAKE_CUDA_ARCHITECTURES 35-virtual)

# Nothing links against NVIDIA's CUDA runtime; every cuda* symbol resolves to
# Ocelot instead.
set(CMAKE_CUDA_RUNTIME_LIBRARY None)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(OCELOT_ROOT
    ""
    CACHE PATH "Root of the Ocelot source tree"
)
set(OCELOT_BUILD
    ""
    CACHE PATH "Directory holding libgpuocelot.so"
)

if(NOT OCELOT_ROOT OR NOT OCELOT_BUILD)
  message(FATAL_ERROR "set OCELOT_ROOT and OCELOT_BUILD")
endif()

add_compile_options(-Wno-deprecated-gpu-targets)

add_library(
  ocelot_bench_common STATIC
  common/bench.cc
)
target_include_directories(
  ocelot_bench_common
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${OCELOT_ROOT}/include"
         "${OCELOT_ROOT}"
)
target_link_libraries(
  ocelot_bench_common
  PUBLIC "${OCELOT_BUILD}/libgpuocelot.so"
)
set_target_properties(
  ocelot_bench_common PROPERTIES BUILD_RPATH "${OCELOT_BUILD}"
                                 INSTALL_RPATH "${OCELOT_BUILD}"
)

set(OCELOT_BENCHMARKS
    cl_fmatmul
    hotspot3D
    srad
    bfs
    nw
    lud
    lavaMD
)

foreach(benchmark IN LISTS OCELOT_BENCHMARKS)
  add_executable(${benchmark} "${benchmark}.cu")
  target_link_libraries(${benchmark} PRIVATE ocelot_bench_common)
  set_target_properties(
    ${benchmark} PROPERTIES BUILD_RPATH "${OCELOT_BUILD}" INSTALL_RPATH
                                                          "${OCELOT_BUILD}"
  )
endforeach()

# Same image in and same place out as the OpenCL srad target.
set(SRAD_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../opencl/rodinia/srad")
target_compile_definitions(
  srad
  PRIVATE INPUT_IMAGE_PATH="${SRAD_SOURCE_DIR}/data/image.pgm"
          OUTPUT_IMAGE_PATH="${CMAKE_BINARY_DIR}/image_out.pgm"
)
