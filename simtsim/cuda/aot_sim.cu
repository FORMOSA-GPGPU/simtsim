#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

typedef signed char int8_t;
typedef int int32_t;
typedef long long int64_t;
#else
#include <cstdint>
#endif

#include "types.h"

namespace cuda {

extern "C" __device__ void execute_barrier() { __syncthreads(); }

#ifdef SIMTSIM_TRACE

#if SIMTSIM_WARP_SIZE > 32
#error "GPU tracing requires a guest warp that fits in one host warp"
#endif

/* Set by the host through cuModuleGetGlobal before every traced launch.
 */
}  // namespace cuda
__device__ uint64_t *g_trace_stats;
__device__ uint32_t g_trace_num_slots;
namespace cuda {

__device__ __forceinline__ uint32_t trace_laneid() {
  uint32_t lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

__device__ __forceinline__ uint32_t trace_slot() {
  uint32_t bid = blockIdx.x + blockIdx.y * gridDim.x +
                 blockIdx.z * (gridDim.x * gridDim.y);
  uint32_t tid = threadIdx.x + threadIdx.y * blockDim.x +
                 threadIdx.z * (blockDim.x * blockDim.y);
  uint32_t block_warps =
      (blockDim.x * blockDim.y * blockDim.z + SIMTSIM_WARP_SIZE - 1) /
      SIMTSIM_WARP_SIZE;
  return bid * block_warps + tid / SIMTSIM_WARP_SIZE;
}

__device__ __forceinline__ void trace_add(uint32_t field, uint32_t slot,
                                          uint64_t val) {
  uint64_t idx = static_cast<uint64_t>(field) * g_trace_num_slots + slot;
  g_trace_stats[idx] += val;
}

__device__ __forceinline__ uint32_t trace_group_mask(uint32_t lane) {
  uint32_t base = (lane / SIMTSIM_WARP_SIZE) * SIMTSIM_WARP_SIZE;
  return (SIMTSIM_WARP_SIZE == 32) ? 0xffffffffu
                                   : (((1u << SIMTSIM_WARP_SIZE) - 1u) << base);
}

extern "C" __device__ void aot_trace_instr(int cls) {
  uint32_t full = __activemask();
  uint32_t lane = trace_laneid();
  uint32_t amask = full & trace_group_mask(lane);
  int active = __popc(amask);
  if (static_cast<int>(lane) != __ffs(amask) - 1) {
    return;
  }
  uint32_t slot = trace_slot();
  trace_add(TRACE_F_INSTR + cls, slot, 1);
  trace_add(TRACE_F_LANE_HIST + active, slot, 1);
}

extern "C" __device__ void aot_trace_mem(uint64_t addr) {
  uint32_t full = __activemask();
  uint32_t lane = trace_laneid();
  uint32_t amask = full & trace_group_mask(lane);
  int active = __popc(amask);
  uint64_t line = addr / 64;

#if __CUDA_ARCH__ >= 700
  uint32_t peers = __match_any_sync(full, line) & amask;
  bool dup = (peers & ((1u << lane) - 1u)) != 0;
#else
  uint32_t base = (lane / SIMTSIM_WARP_SIZE) * SIMTSIM_WARP_SIZE;
  bool dup = false;
  for (uint32_t i = 0; i < SIMTSIM_WARP_SIZE; i++) {
    uint32_t src = base + i;
    uint64_t other = __shfl_sync(full, line, src);
    if (((amask >> src) & 1u) && src < lane && other == line) {
      dup = true;
    }
  }
#endif
  uint32_t unique = __ballot_sync(full, !dup) & amask;

  if (static_cast<int>(lane) != __ffs(amask) - 1) {
    return;
  }
  uint32_t slot = trace_slot();
  trace_add(TRACE_F_MEM_WARP, slot, 1);
  trace_add(TRACE_F_MEM_LANE, slot, static_cast<uint64_t>(active));
  trace_add(TRACE_F_MEM_LINE, slot, static_cast<uint64_t>(__popc(unique)));
}

#endif

extern "C" __device__ void dispatch(uint64_t pc, uint8_t *mem_base,
                                    uint64_t mhartid, uint64_t mscratch);

extern "C" __global__ void aot_sim(uint64_t pc, uint64_t info_ptr,
                                   uint64_t arg_ptr, uint64_t trampoline,
                                   uint8_t *mem_base) {
  uint32_t bid = blockIdx.x + blockIdx.y * gridDim.x +
                 blockIdx.z * (gridDim.x * gridDim.y);
  uint32_t local_tid = threadIdx.x + threadIdx.y * blockDim.x +
                       threadIdx.z * (blockDim.x * blockDim.y);
  /* Start simulation */
  dispatch(pc, mem_base, local_tid, info_ptr + (uint64_t)bid * sizeof(WGInfo));
}

}  // namespace cuda
