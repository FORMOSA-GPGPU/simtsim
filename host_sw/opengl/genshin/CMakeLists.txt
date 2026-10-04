add_executable(
  gl_genshin
  genshin.cc
)

target_link_libraries(
  gl_genshin
  PRIVATE glhelper
)

target_compile_definitions(
  gl_genshin
  PRIVATE AYAKA_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Ayaka"
)
