add_executable(
  hybridsort
  hybridsort.c bucketsort.c mergesort.c
)
target_link_libraries(
  hybridsort
  PRIVATE OpenCL::OpenCL
  PRIVATE m
)
target_compile_definitions(
  hybridsort
  PRIVATE
    ${OCL_DEFAULT_OPTS}
    CL_TARGET_OPENCL_VERSION=120
    VERIFY
    BUCKET_WG_SIZE_1=256
    MERGE_WG_SIZE_1=128
    BUCKETSORT_KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/bucketsort_kernels.cl"
    HISTOGRAM_KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/histogram1024.cl"
    MERGESORT_KERNEL_PATH="${CMAKE_CURRENT_LIST_DIR}/mergesort.cl"
)
