cmake_minimum_required(VERSION 3.28)

project(simtsim LANGUAGES C CXX)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(SIMTSIM_CPU_AOT_ONLY "Build the scalar CPU AOT C library and its tests"
       OFF
)
if(SIMTSIM_CPU_AOT_ONLY)
  include(CpuAot)
  return()
endif()

enable_language(CUDA)
include(ExternalProject)
include(CheckFormosaLLVM)
include(CheckCUDA)
include(CheckAVX)

option(ENABLE_CL "Build host_sw and gpu_sw external projects" OFF)
option(ENABLE_GL "Build OpenGL host programs" OFF)

enable_testing()

if(ENABLE_CL)
  include(FindCustomOpenCL)

  # GPU code
  ExternalProject_Add(
    gpu_sw
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gpu_sw"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/gpu_sw"
    CMAKE_ARGS
      "-DCMAKE_C_COMPILER=${CLANG_EXE}"
      "-DCMAKE_ASM_COMPILER=${CLANG_EXE}"
      "-DCMAKE_C_FLAGS=--target=riscv64-unknown-elf -mcpu=formosa-gpgpu"
      "-DCMAKE_ASM_FLAGS=--target=riscv64-unknown-elf -mcpu=formosa-gpgpu"
      "-DCMAKE_SYSTEM_NAME=Generic"
      "-DCMAKE_SYSTEM_PROCESSOR=riscv64"
      "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"
      "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=${CMAKE_BINARY_DIR}/bin"
      "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=${CMAKE_BINARY_DIR}/lib"
    BUILD_ALWAYS 1
    CONFIGURE_HANDLED_BY_BUILD 1
    INSTALL_COMMAND ""
  )

  # Host
  add_subdirectory(host_sw)
endif()

if(ENABLE_GL)
  include(FindCustomOpenGL)
  add_subdirectory(host_sw/opengl)
endif()

add_subdirectory(third-party)
add_subdirectory(simtsim)
add_subdirectory(test)
