set(SIMTSIM_MESA_ROOT
    ""
    CACHE PATH "Path to the Mesa OpenGL installation"
)

if(NOT SIMTSIM_MESA_ROOT)
  message(
    FATAL_ERROR "SIMTSIM_MESA_ROOT must be set to the Mesa install directory"
  )
endif()

find_path(
  OpenGL_INCLUDE_DIR
  NAMES EGL/egl.h
  HINTS "${SIMTSIM_MESA_ROOT}/include"
  NO_DEFAULT_PATH
)

find_library(
  OpenGL_EGL_LIBRARY
  NAMES EGL
  PATHS "${SIMTSIM_MESA_ROOT}/lib" "${SIMTSIM_MESA_ROOT}/lib64"
  NO_DEFAULT_PATH
)

find_library(
  OpenGL_GLES3_LIBRARY
  NAMES GLESv2
  PATHS "${SIMTSIM_MESA_ROOT}/lib" "${SIMTSIM_MESA_ROOT}/lib64"
  NO_DEFAULT_PATH
)

if(NOT OpenGL_INCLUDE_DIR)
  message(FATAL_ERROR "Could NOT find OpenGL headers in ${SIMTSIM_MESA_ROOT}")
endif()

if(NOT OpenGL_EGL_LIBRARY)
  message(FATAL_ERROR "Could NOT find libEGL in ${SIMTSIM_MESA_ROOT}")
endif()

if(NOT OpenGL_GLES3_LIBRARY)
  message(FATAL_ERROR "Could NOT find libGLESv2 in ${SIMTSIM_MESA_ROOT}")
endif()

message(STATUS "Found OpenGL Headers at: ${OpenGL_INCLUDE_DIR}")

add_library(
  OpenGL::EGL UNKNOWN IMPORTED
)
set_target_properties(
  OpenGL::EGL PROPERTIES IMPORTED_LOCATION "${OpenGL_EGL_LIBRARY}"
                         INTERFACE_INCLUDE_DIRECTORIES "${OpenGL_INCLUDE_DIR}"
)

add_library(
  OpenGL::GLES3 UNKNOWN IMPORTED
)
set_target_properties(
  OpenGL::GLES3
  PROPERTIES IMPORTED_LOCATION "${OpenGL_GLES3_LIBRARY}"
             INTERFACE_INCLUDE_DIRECTORIES "${OpenGL_INCLUDE_DIR}"
)

message(STATUS "Found libEGL at: ${OpenGL_EGL_LIBRARY}")
message(STATUS "Found libGLESv2 at: ${OpenGL_GLES3_LIBRARY}")
