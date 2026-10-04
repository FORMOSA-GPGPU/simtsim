add_executable(
  gl_mono
  mono.cc
)

target_link_libraries(
  gl_mono
  PRIVATE glhelper
)
