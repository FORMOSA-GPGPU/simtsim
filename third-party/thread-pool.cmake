add_library(thread-pool INTERFACE)

target_include_directories(thread-pool
  INTERFACE "${CMAKE_CURRENT_LIST_DIR}/thread-pool/include"
)

target_compile_definitions(thread-pool
  INTERFACE BS_THREAD_POOL_NATIVE_EXTENSIONS
)