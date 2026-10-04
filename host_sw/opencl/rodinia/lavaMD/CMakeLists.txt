add_executable(
  lavaMD
  main.c kernel/kernel_gpu_opencl_wrapper.c util/num/num.c util/timer/timer.c
  util/opencl/opencl.c
)
target_link_libraries(
  lavaMD
  PRIVATE OpenCL::OpenCL
  PRIVATE m
)
target_compile_definitions(
  lavaMD
  PRIVATE ${OCL_DEFAULT_OPTS}
          KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel/kernel_gpu_opencl.cl"
          CL_TARGET_OPENCL_VERSION=120
)
