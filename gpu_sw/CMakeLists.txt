cmake_minimum_required(VERSION 3.28)
project(gpu_sw LANGUAGES ASM C)

list(APPEND CMAKE_MODULE_PATH "${SHARED_CMAKE_MODULES}")

add_subdirectory(kernel)
add_subdirectory(libm)
