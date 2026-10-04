add_executable(
  streamcluster
  streamcluster.cpp
)
target_link_libraries(
  streamcluster
  PRIVATE OpenCL::OpenCL
)
target_compile_definitions(
  streamcluster
  PRIVATE ${OCL_DEFAULT_OPTS}
          KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/Kernels.cl"
          CL_TARGET_OPENCL_VERSION=120
)
