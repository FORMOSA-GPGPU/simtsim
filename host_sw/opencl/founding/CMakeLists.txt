add_subdirectory(common)

add_executable(
  cl_hello
  hello.cc
)
target_link_libraries(
  cl_hello
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_vecadd
  vecadd.cc
)
target_link_libraries(
  cl_vecadd
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_atomic
  atomic.cc
)
target_link_libraries(
  cl_atomic
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_blur
  blur.cc
)
target_link_libraries(
  cl_blur
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_fmatmul
  fmatmul.cc
)
find_package(OpenMP)
target_link_libraries(
  cl_fmatmul
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(cl_fmatmul PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(
  cl_fmatmul_tiled
  fmatmul_tiled.cc
)

target_link_libraries(
  cl_fmatmul_tiled
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_fmatmul_fast
  fmatmul_fast.cc
)

target_link_libraries(
  cl_fmatmul_fast
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_fvecadd
  fvecadd.cc
)
target_link_libraries(
  cl_fvecadd
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_mandelbrot
  mandelbrot.cc
)
target_link_libraries(
  cl_mandelbrot
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_matmul
  matmul.cc
)
target_link_libraries(
  cl_matmul
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(cl_matmul PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(
  cl_raymarch
  raymarch.cc
)
target_link_libraries(
  cl_raymarch
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_raytrace
  raytrace.cc
)
target_link_libraries(
  cl_raytrace
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_scalar_field
  scalar_field.cc
)
target_link_libraries(
  cl_scalar_field
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
)

add_executable(
  cl_sync_stress
  sync_stress.cc
)
target_link_libraries(
  cl_sync_stress
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
  PRIVATE argparse
)

add_executable(
  cl_diverge_stress
  diverge_stress.cc
)
target_link_libraries(
  cl_diverge_stress
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE founding_util
  PRIVATE argparse
)

register_test(cl_hello)
register_test(cl_vecadd)
register_test(cl_atomic)
register_test(cl_fmatmul)
register_test(cl_raytrace)
register_test(cl_raymarch)
