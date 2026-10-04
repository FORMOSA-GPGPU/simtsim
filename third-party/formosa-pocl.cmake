include(ExternalProject)

ExternalProject_Add(
  formosa-pocl
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/formosa-pocl"
  BINARY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/formosa-pocl"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND "${CMAKE_CURRENT_LIST_DIR}/formosa-pocl.sh"
  INSTALL_COMMAND ""
  EXCLUDE_FROM_ALL TRUE
)
