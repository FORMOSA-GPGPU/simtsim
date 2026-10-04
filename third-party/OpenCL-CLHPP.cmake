if(NOT TARGET OpenCL::OpenCL)
    message(STATUS "OpenCL::OpenCL not found. Skipping opencl-clhpp setup.")
    return()
endif()

add_library(opencl-clhpp INTERFACE)
target_include_directories(opencl-clhpp INTERFACE
  ${CMAKE_CURRENT_LIST_DIR}/OpenCL-CLHPP/include
)

target_compile_definitions(opencl-clhpp INTERFACE
  CL_TARGET_OPENCL_VERSION=300
  CL_HPP_TARGET_OPENCL_VERSION=120
  CL_HPP_MINIMUM_OPENCL_VERSION=120
  CL_HPP_ENABLE_EXCEPTIONS
)
target_link_libraries(opencl-clhpp INTERFACE OpenCL::OpenCL)