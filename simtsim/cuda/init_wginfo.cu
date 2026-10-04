#include <cstdint>

#include "init_wginfo.cuh"
#include "types.h"

namespace cuda {

__global__ void init_wginfo(uint8_t *mem_base, dim3 grid_dim, dim3 block_dim,
                            int num_threads, int num_blocks,
                            uint64_t trampoline, uint64_t arg_ptr,
                            uint64_t info_ptr, uint64_t stack_base,
                            uint64_t stack_size, uint64_t local_mem_base,
                            uint64_t local_mem_size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_blocks) return;

  uint32_t bx = tid % grid_dim.x;
  uint32_t by = (tid / grid_dim.x) % grid_dim.y;
  uint32_t bz = tid / (grid_dim.x * grid_dim.y);

  WGInfo *info =
      reinterpret_cast<WGInfo *>(mem_base + info_ptr + tid * sizeof(WGInfo));
  info->local_size[0] = block_dim.x;
  info->local_size[1] = block_dim.y;
  info->local_size[2] = block_dim.z;
  info->num_groups[0] = grid_dim.x;
  info->num_groups[1] = grid_dim.y;
  info->num_groups[2] = grid_dim.z;
  info->wg_id[0] = bx;
  info->wg_id[1] = by;
  info->wg_id[2] = bz;
  info->global_offset[0] = 0;
  info->global_offset[1] = 0;
  info->global_offset[2] = 0;
  info->num_threads = num_threads;
  info->trampoline = trampoline;
  info->kargs = arg_ptr;
  info->stack_base = stack_base + num_threads * stack_size * tid;
  info->stack_size = stack_size;
  info->local_mem_base = local_mem_base + tid * local_mem_size;
  info->local_mem_size = local_mem_size;
}

}  // namespace cuda
