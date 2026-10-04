add_executable(
  nw
  main.cc
)
target_link_libraries(
  nw
  PRIVATE OpenCL::OpenCL
)
target_compile_definitions(
  nw
  PRIVATE ${OCL_DEFAULT_OPTS} KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel.cl"
          CL_TARGET_OPENCL_VERSION=120 RD_WG_SIZE_0=16
)
