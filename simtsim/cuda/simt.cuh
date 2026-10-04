#ifndef SIMT_CUH
#define SIMT_CUH

#include <cstdint>

#include "thread_context.h"

namespace cuda {

/* Number of 2x2 fragment quads packed into one 32-lane CUDA warp (block) by the
   batched fragment path: 8 quads * 4 lanes = 32 threads. */
constexpr uint32_t QUADS_PER_BLOCK = 8;

__global__ void cuda_sim(uint64_t pc, uint64_t info_ptr, uint64_t arg_ptr,
                         uint64_t trampoline, uint64_t stack_base,
                         uint64_t stack_size, uint64_t local_mem_base,
                         uint64_t local_mem_size, uint8_t* mem_base,
                         StackRemapper stack_remapper);

__global__ void cuda_sim_gfx(uint64_t pc, uint64_t info_ptr,
                             uint64_t internal_fb_base, uint8_t* mem_base,
                             StackRemapper stack_remapper);

__global__ void cuda_sim_gfx_vs_batch(uint64_t pc, uint64_t info_base,
                                      uint64_t info_stride,
                                      uint64_t indices_count, uint8_t* mem_base,
                                      StackRemapper stack_remapper);

__global__ void cuda_sim_gfx_batch(uint64_t pc, uint64_t info_base,
                                   uint64_t info_stride, uint32_t num_quads,
                                   uint64_t packed_base, uint32_t rop_atomic,
                                   uint8_t* mem_base,
                                   StackRemapper stack_remapper);

}  // namespace cuda
#endif
