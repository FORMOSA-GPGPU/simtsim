#ifndef THREAD_CONTEXT_H
#define THREAD_CONTEXT_H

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

namespace cuda {

struct StackRemapper {
  bool enable = false;
  uint64_t stack_start = 0;
  uint64_t stack_end = 0;
  uint64_t bit_width_stack = 0;
  uint64_t mask_stack = 0;
  uint64_t bit_width_tid = 0;
  uint64_t mask_tid = 0;
  uint64_t mask_base = 0;
};

struct ThreadContext {
  uint64_t gpr[32];
  uint64_t pc;
  uint8_t *mem_base;
  uint64_t mhartid;
  uint64_t mscratch;
  StackRemapper stack_remapper;
  /* Base of the per-bin internal framebuffer tile (graphics ROP target) */
  uint64_t gfx_internal_fb_base;
  /* When non-zero, exec_gfx_rop targets this packed depth|color framebuffer by
     absolute pixel (cuda_full path) instead of the per-bin tile. The resolve
     method is selected by gfx_rop_atomic. */
  uint64_t gfx_packed_base;
  /* Within the packed path: true uses a 64-bit atomicMin for order-independent
     opaque draws (one-launch); false does a non-atomic depth-test/blend
     read-modify-write (per-primitive serialized blend / no-depth-test path). */
  bool gfx_rop_atomic;
  /* When packed, the fsa_swap shuffle re-bases into this quad's four-lane group
     starting at warp lane gfx_quad_lane_base. */
  bool gfx_quad_packed;
  uint32_t gfx_quad_lane_base;

/* Return a pointer to physical VRAM given a simulated addr */
#ifdef __CUDACC__
  __device__ __forceinline__ uint64_t remap_addr(uint64_t original_addr) const {
    constexpr uint64_t bit_granularity = 3;
    constexpr uint64_t mask_granularity = 0x7;
    const StackRemapper &r = stack_remapper;
    bool is_stack =
        original_addr >= r.stack_start && original_addr <= r.stack_end;
    if (!r.enable || !is_stack) {
      return original_addr;
    }
    uint64_t relative_addr = original_addr - r.stack_start;
    uint64_t local_stack_offset = relative_addr & r.mask_stack;
    uint64_t tid = (relative_addr >> r.bit_width_stack) & r.mask_tid;
    uint64_t base_addr = r.stack_start + (relative_addr & r.mask_base);
    uint64_t byte_offset = local_stack_offset & mask_granularity;
    uint64_t stack_index = local_stack_offset >> bit_granularity;
    uint64_t new_index_part = stack_index
                              << (r.bit_width_tid + bit_granularity);
    uint64_t new_tid_part = tid << bit_granularity;
    return base_addr + new_index_part + new_tid_part + byte_offset;
  }

  template <typename T>
  __device__ __forceinline__ T *dev_ptr(uint64_t vaddr) const {
    /* Graphics shaders self-assign their stack from the info struct's
       stack_base into the simulated arena, so the stack is just mem_base + addr
       like any other access. remap_addr only applies the compute StackRemapper,
       which graphics never installs. */
    vaddr = remap_addr(vaddr);
    return reinterpret_cast<T *>(mem_base + vaddr);
  }
#endif
};

}  // namespace cuda
#endif
