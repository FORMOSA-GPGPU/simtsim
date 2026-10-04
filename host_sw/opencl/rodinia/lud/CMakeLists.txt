add_executable(
  lud
  main.cc common.c
)
target_link_libraries(
  lud
  PRIVATE OpenCL::OpenCL
  PRIVATE m
)
target_compile_definitions(
  lud
  PRIVATE ${OCL_DEFAULT_OPTS} KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel.cl"
          CL_TARGET_OPENCL_VERSION=120
)
