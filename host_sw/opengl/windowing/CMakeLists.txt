add_executable(
  gl_windowing
  main.cc windowing.cc
)

target_compile_definitions(
  gl_windowing
  PRIVATE WINDOWING_TEXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/landscape.png"
)

target_link_libraries(
  gl_windowing
  PRIVATE glhelper
)

add_executable(
  gl_windowing_motion
  motion.cc windowing.cc
)

target_compile_definitions(
  gl_windowing_motion
  PRIVATE WINDOWING_TEXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/landscape.png"
)

target_compile_features(gl_windowing_motion PRIVATE cxx_std_17)

target_link_libraries(
  gl_windowing_motion
  PRIVATE glhelper
)

find_package(X11 REQUIRED)

add_executable(
  gl_windowing_x11
  windowing_x11.cc x11_context.cc windowing.cc
)

target_compile_definitions(
  gl_windowing_x11
  PRIVATE WINDOWING_TEXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/landscape.png"
)

target_compile_features(gl_windowing_x11 PRIVATE cxx_std_17)

target_link_libraries(
  gl_windowing_x11
  PRIVATE glhelper X11::X11
)
