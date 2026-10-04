add_library(
  gpum STATIC
  "sin.c"
  "cos.c"
  "ldexp.c"
  "sinf.c"
  "cosf.c"
  "ldexpf.c"
  "exp2f.c"
  "log2f.c"
  "floor.c"
  # Internal
  "error.c"
  "__sin.c"
  "__cos.c"
  "__rem_pio2.c"
  "__rem_pio2f.c"
  "__rem_pio2_large.c"
  "sindf.c"
  "cosdf.c"
  "exp2f_data.c"
  "log2f_data.c"
  "scalbn.c"
  "scalbnf.c"
)

target_compile_options(
  gpum
  PRIVATE "-nostdinc" "-ffreestanding" "-fno-builtin" "-ffunction-sections"
          "-fdata-sections" "-O3"
)

target_include_directories(
  gpum
  PRIVATE ${CMAKE_CURRENT_LIST_DIR}
)
