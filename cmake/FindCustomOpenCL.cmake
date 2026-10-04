option(USE_HOST_CL "Use system opencl" OFF)

if(NOT DEFINED _LAST_USE_HOST_CL)
  set(_LAST_USE_HOST_CL
      ${USE_HOST_CL}
      CACHE INTERNAL ""
  )
endif()

# Force trigger recompilation on opencl dependent targets
if(NOT USE_HOST_CL STREQUAL _LAST_USE_HOST_CL)
  message(STATUS "USE_HOST_CL changed! Clearing OpenCL cache...")
  unset(OpenCL_LIBRARY CACHE)
  unset(OpenCL_INCLUDE_DIR CACHE)
  unset(OpenCL_INCLUDE_DIRS CACHE)
  unset(OpenCL_LIBRARIES CACHE)
  set(_LAST_USE_HOST_CL
      ${USE_HOST_CL}
      CACHE INTERNAL ""
  )
endif()

if(USE_HOST_CL)
  message(STATUS "Using system OpenCL")
  find_package(OpenCL REQUIRED)
  return()
endif()

set(SIMTSIM_POCL_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/formosa-pocl/install"
    CACHE PATH "Path to the PoCL OpenCL driver installation"
)

if(NOT SIMTSIM_POCL_ROOT)
  message(
    FATAL_ERROR "SIMTSIM_POCL_ROOT must be set to the PoCL install directory"
  )
endif()

set(OpenCL_ROOT "${SIMTSIM_POCL_ROOT}")

find_path(OpenCL_INCLUDE_DIR NAMES CL/cl.h OpenCL/cl.h)

find_library(
  OpenCL_LIBRARY
  NAMES OpenCL
  PATHS "${SIMTSIM_POCL_ROOT}/lib" "${SIMTSIM_POCL_ROOT}/lib64"
  NO_DEFAULT_PATH
)

if(NOT OpenCL_INCLUDE_DIR)
  message(
    FATAL_ERROR
      "Could NOT find OpenCL headers. Please install them (e.g., 'sudo apt install opencl-headers')."
  )
endif()

if(NOT OpenCL_LIBRARY)
  message(
    FATAL_ERROR "Could NOT find custom PoCL library in ${SIMTSIM_POCL_ROOT}"
  )
endif()

message(STATUS "Found OpenCL Headers at: ${OpenCL_INCLUDE_DIR}")

add_library(
  OpenCL::OpenCL UNKNOWN IMPORTED
)
set_target_properties(
  OpenCL::OpenCL
  PROPERTIES IMPORTED_LOCATION "${OpenCL_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES
                                                   "${OpenCL_INCLUDE_DIR}"
)

message(STATUS "Found OpenCL Library at: ${OpenCL_LIBRARY}")
