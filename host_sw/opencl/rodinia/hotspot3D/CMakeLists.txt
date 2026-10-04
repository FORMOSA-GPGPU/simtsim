add_executable(
  hotspot3D
  main.c CL_helper.c
)
target_link_libraries(
  hotspot3D
  PRIVATE OpenCL::OpenCL
  PRIVATE m
)
target_compile_definitions(
  hotspot3D
  PRIVATE ${OCL_DEFAULT_OPTS}
          KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/hotspotKernel.cl"
          CL_TARGET_OPENCL_VERSION=120
)
