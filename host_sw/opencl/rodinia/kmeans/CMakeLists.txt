add_executable(
  kmeans
  main.cc cluster.c getopt.c kmeans_clustering.c read_input.c rmse.c
)
target_link_libraries(
  kmeans
  PRIVATE OpenCL::OpenCL
)
target_compile_definitions(
  kmeans
  PRIVATE ${OCL_DEFAULT_OPTS} KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel.cl"
          CL_TARGET_OPENCL_VERSION=120
)
