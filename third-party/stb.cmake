add_library(stb INTERFACE)

target_include_directories(stb
  INTERFACE ${CMAKE_CURRENT_LIST_DIR}/stb
)

set(STB_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/stb")
