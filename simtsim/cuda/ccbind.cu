#include <cstdint>
#include <cstdio>

#include "ccbind.h"
#include "init_wginfo.cuh"
#include "simt.cuh"
#include "types.h"

namespace cuda {
void launch_cuda_sim(Dim3 grid_dim, Dim3 block_dim, uint64_t pc,
                     uint64_t info_ptr, uint64_t arg_ptr, uint64_t trampoline,
                     uint64_t stack_base, uint64_t stack_size,
                     uint64_t local_mem_base, uint64_t local_mem_size,
                     uint8_t *mem_base, StackRemapper stack_remapper) {
  dim3 gd = {grid_dim.x, grid_dim.y, grid_dim.z};
  dim3 bd = {block_dim.x, block_dim.y, block_dim.z};
  cuda_sim<<<gd, bd>>>(pc, info_ptr, arg_ptr, trampoline, stack_base,
                       stack_size, local_mem_base, local_mem_size, mem_base,
                       stack_remapper);

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_cuda_sim_gfx(Dim3 grid_dim, Dim3 block_dim, uint64_t pc,
                         uint64_t info_ptr, uint64_t internal_fb_base,
                         uint8_t *mem_base, StackRemapper stack_remapper) {
  dim3 gd = {grid_dim.x, grid_dim.y, grid_dim.z};
  dim3 bd = {block_dim.x, block_dim.y, block_dim.z};
  cuda_sim_gfx<<<gd, bd>>>(pc, info_ptr, internal_fb_base, mem_base,
                           stack_remapper);

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_cuda_sim_gfx_vs_batch(uint64_t pc, uint64_t info_base,
                                  uint64_t info_stride, uint32_t num_workgroups,
                                  uint32_t wg_size, uint64_t indices_count,
                                  uint8_t *mem_base,
                                  StackRemapper stack_remapper) {
  if (num_workgroups == 0) {
    return;
  }
  /* One block per workgroup, wg_size threads each. All workgroups run in a
     single launch; no per-launch sync here (the draw path synchronizes once at
     the stage end). */
  dim3 gd = {num_workgroups, 1, 1};
  dim3 bd = {wg_size, 1, 1};
  cuda_sim_gfx_vs_batch<<<gd, bd>>>(pc, info_base, info_stride, indices_count,
                                    mem_base, stack_remapper);

  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_cuda_sim_gfx_batch(uint64_t pc, uint64_t info_base,
                               uint64_t info_stride, uint32_t num_quads,
                               uint64_t packed_base, uint32_t rop_atomic,
                               uint8_t *mem_base,
                               StackRemapper stack_remapper) {
  if (num_quads == 0) {
    return;
  }
  /* QUADS_PER_BLOCK quads per 32-lane warp. With rop_atomic the caller issues a
     single launch over every quad (atomicMin resolves order); otherwise the
     same-stream per-primitive launches stay sequential (ROP order). No
     per-launch sync here; the draw path synchronizes once at the stage end. */
  dim3 gd = {(num_quads + QUADS_PER_BLOCK - 1) / QUADS_PER_BLOCK, 1, 1};
  dim3 bd = {QUADS_PER_BLOCK * 4, 1, 1};
  cuda_sim_gfx_batch<<<gd, bd>>>(pc, info_base, info_stride, num_quads,
                                 packed_base, rop_atomic, mem_base,
                                 stack_remapper);

  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_init_wginfo(Dim3 gridDim, uint8_t *mem_base, Dim3 block_dim,
                        int num_threads, uint64_t trampoline, uint64_t arg_ptr,
                        uint64_t info_ptr, uint64_t stack_base,
                        uint64_t stack_size, uint64_t local_mem_base,
                        uint64_t local_mem_size) {
  int num_blocks = gridDim.x * gridDim.y * gridDim.z;
  dim3 gd = {(static_cast<unsigned>(num_blocks) + 255) / 256};
  dim3 bd = {256};
  dim3 gd1 = {gridDim.x, gridDim.y, gridDim.z};
  dim3 bd1 = {block_dim.x, block_dim.y, block_dim.z};
  init_wginfo<<<gd, bd>>>(mem_base, gd1, bd1, num_threads, num_blocks,
                          trampoline, arg_ptr, info_ptr, stack_base, stack_size,
                          local_mem_base, local_mem_size);
}

}  // namespace cuda
