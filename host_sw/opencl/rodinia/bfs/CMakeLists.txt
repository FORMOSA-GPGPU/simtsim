add_executable(
  bfs
  main.cc
)
target_link_libraries(
  bfs
  PRIVATE OpenCL::OpenCL
)
target_compile_definitions(
  bfs
  PRIVATE ${OCL_DEFAULT_OPTS} KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/kernel.cl"
          CL_TARGET_OPENCL_VERSION=120
)
