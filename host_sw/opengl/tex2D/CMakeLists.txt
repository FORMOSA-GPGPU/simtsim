add_executable(
  gl_tex2D
  tex2D.cc
)

target_link_libraries(
  gl_tex2D
  PRIVATE glhelper
)
