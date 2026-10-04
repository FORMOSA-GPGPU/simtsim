add_executable(
  gl_tex_cube
  tex_cube.cc
)

target_link_libraries(
  gl_tex_cube
  PRIVATE glhelper
)
