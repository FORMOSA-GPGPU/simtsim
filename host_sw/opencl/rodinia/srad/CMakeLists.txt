add_executable(
  srad
  main.c kernel/kernel_gpu_opencl_wrapper.c util/graphics/graphics.c
  util/graphics/resize.c util/opencl/opencl.c util/timer/timer.c
)
target_link_libraries(
  srad
  PRIVATE OpenCL::OpenCL
  PRIVATE m
)
target_compile_definitions(
  srad
  PRIVATE ${OCL_DEFAULT_OPTS}
          KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel/kernel_gpu_opencl.cl"
          KERNEL_INCLUDE_PATH="${CMAKE_CURRENT_LIST_DIR}"
          INPUT_IMAGE_PATH="${CMAKE_CURRENT_LIST_DIR}/data/image.pgm"
          OUTPUT_IMAGE_PATH="${CMAKE_CURRENT_BINARY_DIR}/image_out.pgm"
          CL_TARGET_OPENCL_VERSION=120
)
