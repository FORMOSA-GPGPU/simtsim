set(FORMOSA_LLVM_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/formosa-llvm/install"
    CACHE PATH "Path to the custom Formosa LLVM installation"
)

find_package(
  LLVM REQUIRED CONFIG HINTS "${FORMOSA_LLVM_ROOT}/lib/cmake/llvm"
  "${FORMOSA_LLVM_ROOT}"
)

message(STATUS "Found LLVM Version: ${LLVM_PACKAGE_VERSION}")

find_program(
  CLANG_EXE
  NAMES clang
  PATHS "${LLVM_TOOLS_BINARY_DIR}"
  NO_DEFAULT_PATH
)

if(NOT CLANG_EXE)
  message(
    FATAL_ERROR
      "Could not find clang in LLVM tools dir: ${LLVM_TOOLS_BINARY_DIR}"
  )
endif()

message(STATUS "Found Clang: ${CLANG_EXE}")

set(llvm_libs ${LLVM_AVAILABLE_LIBS})

execute_process(
  COMMAND "${CLANG_EXE}" -mcpu=formosa-gpgpu -fsyntax-only -x c /dev/null
  RESULT_VARIABLE _formosa_flag_result
  OUTPUT_QUIET ERROR_QUIET
)

if(NOT _formosa_flag_result EQUAL 0)
  message(
    FATAL_ERROR
      "Clang at ${CLANG_EXE} does not support -mcpu=formosa-gpgpu. A Formosa-capable LLVM is required."
  )
endif()

message(STATUS "Clang supports -mcpu=formosa-gpgpu")
