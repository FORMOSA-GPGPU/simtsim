add_executable(
  gl_swamp_island
  swamp_island.cc
)

target_link_libraries(
  gl_swamp_island
  PRIVATE glhelper
)
