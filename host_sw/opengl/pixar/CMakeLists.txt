find_package(X11 REQUIRED)

add_executable(
  gl_pixar
  pixar.cc gltf_scene.cc
  ${CMAKE_SOURCE_DIR}/host_sw/opengl/windowing/x11_context.cc
)

target_include_directories(
  gl_pixar
  PRIVATE ${CMAKE_SOURCE_DIR}/host_sw/opengl/windowing
)

target_compile_features(gl_pixar PRIVATE cxx_std_17)

target_compile_definitions(
  gl_pixar
  PRIVATE PIXAR_GLB_PATH="${CMAKE_CURRENT_SOURCE_DIR}/pixar.glb"
)

target_link_libraries(
  gl_pixar
  PRIVATE glhelper cgltf X11::X11
)
