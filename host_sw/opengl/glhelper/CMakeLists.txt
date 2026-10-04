set(EGL_VENDOR_JSON_PATH
    ""
    CACHE STRING "Path to EGL vendor JSON file"
)
set(EGL_VENDOR_PATH ${EGL_VENDOR_JSON_PATH})

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/host_sw/opengl/glhelper/include")
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/config/config.h.in"
  "${CMAKE_BINARY_DIR}/host_sw/opengl/glhelper/include/config.h"
)

add_library(
  glhelper STATIC
  src/headless.cc src/shader.cc src/texture.cc src/camera.cc src/util.cc
  src/gpu_timer.cc
)

target_include_directories(
  glhelper
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_BINARY_DIR}/host_sw/opengl/glhelper/include
)

target_link_libraries(
  glhelper
  PUBLIC OpenGL::EGL
  PUBLIC OpenGL::GLES3
  PUBLIC glad_egl
  PUBLIC stb
  PUBLIC glm::glm
)
