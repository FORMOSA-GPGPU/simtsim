function(add_gpu_kernel target_name)
  set(GFX_TARGET_NAME "${target_name}")
  add_executable(${GFX_TARGET_NAME} "start.S" "${target_name}.c")
  set(LINKER_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/linker.ld)
  set_target_properties(
    ${GFX_TARGET_NAME} PROPERTIES LINK_DEPENDS ${LINKER_SCRIPT}
                                  OUTPUT_NAME "${GFX_TARGET_NAME}.elf"
  )
  target_compile_options(
    ${GFX_TARGET_NAME} PRIVATE -ffunction-sections -fdata-sections -ggdb3 -O3
  )
  target_link_options(
    ${GFX_TARGET_NAME}
    PRIVATE
    -fuse-ld=lld
    -Wl,--gc-sections
    -T
    "${LINKER_SCRIPT}"
    -static
    -nostdlib
  )
endfunction()

add_gpu_kernel(vecadd)
add_gpu_kernel(matmul)
add_gpu_kernel(fvecadd)
add_gpu_kernel(fmatmul)
add_gpu_kernel(blur)
add_gpu_kernel(mandelbrot)
add_gpu_kernel(raytrace)
add_gpu_kernel(scalar_field)
add_gpu_kernel(raymarch)
add_gpu_kernel(atomic)
