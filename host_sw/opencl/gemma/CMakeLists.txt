add_executable(
  gemma
  gemma.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  gemma
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE argparse::argparse
)

target_compile_definitions(
  gemma
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  gemma
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

add_executable(
  verify_layer_e2e
  verify_layer_e2e.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  verify_layer_e2e
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
)

target_compile_definitions(
  verify_layer_e2e
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  verify_layer_e2e
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

add_executable(
  verify_layer_breakdown
  verify_layer_breakdown.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  verify_layer_breakdown
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
)

target_compile_definitions(
  verify_layer_breakdown
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  verify_layer_breakdown
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

add_executable(
  verify_full
  verify_full.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  verify_full
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
)

target_compile_definitions(
  verify_full
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  verify_full
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

add_executable(
  bench_layer_breakdown
  bench_layer_breakdown.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  bench_layer_breakdown
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE argparse::argparse
)

target_compile_definitions(
  bench_layer_breakdown
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  bench_layer_breakdown
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)

add_executable(
  bench_single_pass
  bench_single_pass.cc model_loader.cc gemma_transformer_layer.cc
)

target_link_libraries(
  bench_single_pass
  PRIVATE opencl-clhpp
  PRIVATE fmt::fmt
  PRIVATE argparse::argparse
)

target_compile_definitions(
  bench_single_pass
  PRIVATE SIMTSIM_ROOT="${CMAKE_SOURCE_DIR}"
)

target_compile_options(
  bench_single_pass
  PRIVATE $<$<CONFIG:Debug>:-ggdb3 -O0>
)
