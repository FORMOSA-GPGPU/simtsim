add_executable(
  gaussian
  main.cc clutils.cpp utils.cpp
)
target_link_libraries(
  gaussian
  PRIVATE OpenCL::OpenCL
)
target_compile_definitions(
  gaussian
  PRIVATE ${OCL_DEFAULT_OPTS} KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel.cl"
          CL_TARGET_OPENCL_VERSION=120
)
