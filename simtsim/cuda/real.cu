#include <cuda/atomic>

#include "cuda/aot_sim.cu"
#include "real_cuda.h"

namespace cuda {

static __device__ RealState &state(uint64_t base) {
  return *reinterpret_cast<RealState *>(base);
}

static __device__ void check_group(const RealState &s) {
  cuda::atomic_ref<const uint32_t, cuda::thread_scope_device> trapped(
      s.groups[blockIdx.x].trapped);
  if (trapped.load(cuda::memory_order_relaxed)) asm volatile("exit;");
}

extern "C" __device__ void check_stop(uint64_t base) {
  auto &s = state(base);
  if (*reinterpret_cast<volatile uint32_t *>(s.stop)) asm volatile("exit;");
  check_group(s);
}

extern "C" __device__ void guest_trap(uint64_t base, uint64_t cause,
                                      uint64_t pc, uint64_t value) {
  Group &g = state(base).groups[blockIdx.x];
  if (!atomicCAS(&g.trapped, 0u, 1u)) {
    g.trap = {cause, pc, value};
  }
  asm volatile("exit;");
}

// Validate before dereferencing. Each CUDA block has its own SM-private
// windows, even when two groups use the same numerical guest address.
extern "C" __device__ uint64_t checked_address(uint64_t base, uint64_t addr,
                                               uint64_t pc, uint32_t width,
                                               uint32_t store) {
  if (addr & (width - 1)) guest_trap(base, store ? 6 : 4, pc, addr);
  auto &s = state(base);
  // A peer can trap between block entry and a store or atomic.
  if (store) check_group(s);
  const auto &r = s.resources;
  constexpr uint32_t threads = 16 * SIMTSIM_WARP_SIZE;
  uint64_t stack_size = uint64_t{threads} * r.stack_bytes_per_thread;
  uint8_t *scratch = s.scratch + blockIdx.x * (stack_size + r.local_mem_size);
  if (width <= r.local_mem_size &&
      addr - r.local_mem_base <= r.local_mem_size - width)
    return reinterpret_cast<uint64_t>(scratch + stack_size +
                                      (addr - r.local_mem_base));

  auto *regions = reinterpret_cast<const SimtsimRealRegion *>(&s + 1);
  unsigned i = 0;
  for (; i < s.region_count; ++i)
    if (width <= regions[i].size &&
        addr - regions[i].base <= regions[i].size - width)
      break;
  if (i == s.region_count) guest_trap(base, store ? 7 : 5, pc, addr);

  uint64_t offset = addr - r.stack_base;
  if (width <= stack_size && offset <= stack_size - width) {
    if (s.remap) {
      uint64_t tid = offset / r.stack_bytes_per_thread;
      uint64_t word = (offset % r.stack_bytes_per_thread) / 8;
      offset = word * threads * 8 + tid * 8 + (offset & 7);
    }
    return reinterpret_cast<uint64_t>(scratch + offset);
  }
  return reinterpret_cast<uint64_t>(s.backing + addr);
}

extern "C" __device__ void warp_barrier() {
  unsigned first = (threadIdx.x % warpSize) & ~(SIMTSIM_WARP_SIZE - 1);
  __syncwarp(((1u << SIMTSIM_WARP_SIZE) - 1) << first);
}

}  // namespace cuda
