add_executable(
  glmark2_shading
  cat_model.cc common.cc shading.cc
)

target_compile_definitions(
  glmark2_shading
  PRIVATE GLMARK2_CAT_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/cat.3ds"
)

target_link_libraries(
  glmark2_shading
  PRIVATE glhelper
)

add_executable(
  glmark2_pulsar
  common.cc pulsar.cc
)

target_link_libraries(
  glmark2_pulsar
  PRIVATE glhelper
)

add_executable(
  glmark2_texture
  common.cc cube_model.cc texture.cc
)

target_compile_definitions(
  glmark2_texture
  PRIVATE
    GLMARK2_CRATE_TEXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/crate-base.png"
    GLMARK2_CUBE_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/cube.3ds"
)

target_link_libraries(
  glmark2_texture
  PRIVATE glhelper
)
