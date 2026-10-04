#include <cstdio>

#include "decode.cuh"
#include "execute.cuh"
#include "simt.cuh"
#include "thread_context.h"
#include "types.h"

namespace cuda {

__device__ static __forceinline__ void setup_info(int bid, uint64_t info_ptr,
                                                  uint64_t arg_ptr,
                                                  uint64_t trampoline,
                                                  uint64_t stack_base,
                                                  uint64_t stack_size,
                                                  uint64_t local_mem_base,
                                                  uint64_t local_mem_size,
                                                  uint8_t *mem_base) {
  WGInfo *info =
      reinterpret_cast<WGInfo *>(mem_base + info_ptr + bid * sizeof(WGInfo));
  info->wg_id[0] = blockIdx.x;
  info->wg_id[1] = blockIdx.y;
  info->wg_id[2] = blockIdx.z;
  info->local_size[0] = blockDim.x;
  info->local_size[1] = blockDim.y;
  info->local_size[2] = blockDim.z;
  info->num_groups[0] = gridDim.x;
  info->num_groups[1] = gridDim.y;
  info->num_groups[2] = gridDim.z;
  info->global_offset[0] = 0;
  info->global_offset[1] = 0;
  info->global_offset[2] = 0;
  info->kargs = arg_ptr;
  info->num_threads = blockDim.x * blockDim.y * blockDim.z;
  info->trampoline = trampoline;
  info->stack_base = stack_base + info->num_threads * stack_size * bid;
  info->stack_size = stack_size;
  info->local_mem_base = local_mem_base + bid * local_mem_size;
  info->local_mem_size = local_mem_size;
}

__global__ void cuda_sim(uint64_t pc, uint64_t info_ptr, uint64_t arg_ptr,
                         uint64_t trampoline, uint64_t stack_base,
                         uint64_t stack_size, uint64_t local_mem_base,
                         uint64_t local_mem_size, uint8_t *mem_base,
                         StackRemapper stack_remapper) {
  uint32_t bid = blockIdx.x + blockIdx.y * gridDim.x +
                 blockIdx.z * (gridDim.x * gridDim.y);
  uint32_t local_tid = threadIdx.x + threadIdx.y * blockDim.x +
                       threadIdx.z * (blockDim.x * blockDim.y);

  /* Setup up WGInfo with first thread */
  if (local_tid == 0) {
    setup_info(bid, info_ptr, arg_ptr, trampoline, stack_base, stack_size,
               local_mem_base, local_mem_size, mem_base);
  }
  __syncthreads();

  /* Setup context */
  RVInstr instr;
  ThreadContext context = {
      .pc = pc,
      .mem_base = mem_base,
      .mhartid = local_tid,
      .mscratch = info_ptr + (uint64_t)bid * sizeof(WGInfo),
      .stack_remapper = stack_remapper,
  };

  /* Start simulation */
  ExecResult res = ExecResult::NORMAL;
  while (res == ExecResult::NORMAL) {
    uint32_t word = *context.dev_ptr<uint32_t>(context.pc);
    decode(instr, word);
    res = exec_instr(context, instr);
  }
}

/* One CUDA block runs one graphics workgroup. mscratch is the raw
   GfxVSInfo/GfxFSInfo at info_ptr (no WGInfo), mhartid the local thread id; the
   shader self-assigns its stack from mhartid. */
__global__ void cuda_sim_gfx(uint64_t pc, uint64_t info_ptr,
                             uint64_t internal_fb_base, uint8_t *mem_base,
                             StackRemapper stack_remapper) {
  uint32_t local_tid = threadIdx.x + threadIdx.y * blockDim.x +
                       threadIdx.z * (blockDim.x * blockDim.y);

  RVInstr instr;
  ThreadContext context = {
      .pc = pc,
      .mem_base = mem_base,
      .mhartid = local_tid,
      .mscratch = info_ptr,
      .stack_remapper = stack_remapper,
      .gfx_internal_fb_base = internal_fb_base,
  };

  ExecResult res = ExecResult::NORMAL;
  while (res == ExecResult::NORMAL) {
    uint32_t word = *context.dev_ptr<uint32_t>(context.pc);
    decode(instr, word);
    res = exec_instr(context, instr);
  }
}

/* Batched vertex path: one CUDA block per workgroup, blockDim.x threads each.
   Each block reads its own GfxVSInfo indexed by blockIdx (mscratch), mhartid is
   the local thread id, and the shader self-assigns its stack from that record's
   stack_base. Tail threads past indices_count return early, mirroring how the
   per-workgroup path bounded the last (partial) workgroup with a smaller block. */
__global__ void cuda_sim_gfx_vs_batch(uint64_t pc, uint64_t info_base,
                                      uint64_t info_stride,
                                      uint64_t indices_count, uint8_t *mem_base,
                                      StackRemapper stack_remapper) {
  uint64_t global = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global >= indices_count) {
    return;
  }

  RVInstr instr;
  ThreadContext context = {
      .pc = pc,
      .mem_base = mem_base,
      .mhartid = threadIdx.x,
      .mscratch = info_base + static_cast<uint64_t>(blockIdx.x) * info_stride,
      .stack_remapper = stack_remapper,
      .gfx_internal_fb_base = 0,
  };

  ExecResult res = ExecResult::NORMAL;
  while (res == ExecResult::NORMAL) {
    uint32_t word = *context.dev_ptr<uint32_t>(context.pc);
    decode(instr, word);
    res = exec_instr(context, instr);
  }
}

/* QUADS_PER_BLOCK 2x2 quads pack into one 32-lane warp: quad q owns lanes
   [4q, 4q+3]. mhartid stays the quad-local lane (0..3); each quad's GfxFSInfo
   carries a disjoint stack_base (baked at rasterize time), and
   gfx_quad_lane_base re-bases the texture-derivative shuffle into the quad. ROP
   targets the packed depth|color framebuffer by absolute pixel: rop_atomic
   selects the one-launch opaque atomicMin (every primitive's quads run
   together, order-independent), else a non-atomic depth-test/blend RMW for the
   per-primitive serialized blend / no-depth-test path. */
__global__ void cuda_sim_gfx_batch(uint64_t pc, uint64_t info_base,
                                   uint64_t info_stride, uint32_t num_quads,
                                   uint64_t packed_base, uint32_t rop_atomic,
                                   uint8_t *mem_base,
                                   StackRemapper stack_remapper) {
  uint32_t quad_in_block = threadIdx.x >> 2;
  uint32_t lane_in_quad = threadIdx.x & 3u;
  uint32_t global_quad = blockIdx.x * QUADS_PER_BLOCK + quad_in_block;
  if (global_quad >= num_quads) {
    return;
  }

  RVInstr instr;
  ThreadContext context = {
      .pc = pc,
      .mem_base = mem_base,
      .mhartid = lane_in_quad,
      .mscratch = info_base + static_cast<uint64_t>(global_quad) * info_stride,
      .stack_remapper = stack_remapper,
      .gfx_internal_fb_base = 0,
      .gfx_packed_base = packed_base,
      .gfx_rop_atomic = rop_atomic != 0,
      .gfx_quad_packed = true,
      .gfx_quad_lane_base = threadIdx.x & ~3u,
  };

  ExecResult res = ExecResult::NORMAL;
  while (res == ExecResult::NORMAL) {
    uint32_t word = *context.dev_ptr<uint32_t>(context.pc);
    decode(instr, word);
    res = exec_instr(context, instr);
  }
}

}  // namespace cuda
