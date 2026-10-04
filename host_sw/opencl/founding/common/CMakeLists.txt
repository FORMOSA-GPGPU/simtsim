add_library(
  founding_util STATIC
  util.cc
)

target_link_libraries(
  founding_util
  PUBLIC fmt::fmt
  PUBLIC stb
)

target_compile_definitions(
  founding_util
  PRIVATE SIMTSIM_ROOT=${SIMTSIM_ROOT}
)
