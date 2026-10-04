add_library(cgltf INTERFACE)

target_include_directories(cgltf
  INTERFACE ${CMAKE_CURRENT_LIST_DIR}/cgltf
)

set(CGLTF_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/cgltf")
