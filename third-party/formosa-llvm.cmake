include(ExternalProject)

ExternalProject_Add(
  formosa-llvm
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/formosa-llvm"
  BINARY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/formosa-llvm"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND "${CMAKE_CURRENT_LIST_DIR}/formosa-llvm.sh"
  INSTALL_COMMAND ""
  EXCLUDE_FROM_ALL TRUE
)
