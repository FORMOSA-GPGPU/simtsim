add_library(
  test_util STATIC
  util.cc
)

target_link_libraries(
  test_util
  PUBLIC simtsim
  PUBLIC fmt::fmt
  PUBLIC stb
)

target_compile_definitions(
  test_util
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}/"
)

target_include_directories(
  test_util
  PUBLIC "${CMAKE_CURRENT_LIST_DIR}"
)

add_dependencies(test_util copy_assets)
