add_executable(
  gl_voxel
  voxel.cc
)

target_link_libraries(
  gl_voxel
  PRIVATE glhelper
)

add_executable(
  gl_voxel_motion
  voxel.cc
)

target_compile_definitions(
  gl_voxel_motion
  PRIVATE VOXEL_MOTION
)

target_compile_features(gl_voxel_motion PRIVATE cxx_std_17)

target_link_libraries(
  gl_voxel_motion
  PRIVATE glhelper
)
