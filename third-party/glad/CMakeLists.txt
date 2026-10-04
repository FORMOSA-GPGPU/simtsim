add_library(glad_egl STATIC src/egl.c src/gles2.c)
target_include_directories(glad_egl PUBLIC "include")
target_link_libraries(glad_egl PUBLIC ${CMAKE_DL_LIBS})
