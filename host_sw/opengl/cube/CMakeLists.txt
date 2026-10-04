add_executable(
  gl_cube
  cube.cc
)

target_link_libraries(
  gl_cube
  PRIVATE glhelper
)
