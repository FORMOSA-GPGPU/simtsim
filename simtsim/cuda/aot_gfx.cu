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

/* Barrier helper referenced by translated shaders (FSA_BAR). */
extern "C" __device__ void execute_barrier() { __syncthreads(); }

/* Several 2x2 fragment quads share one 32-lane warp in the batched path. */
constexpr uint32_t QUADS_PER_BLOCK = 8;

/* The AOT shader entry, linked from the shader's PTX. First four args match the
   compute ABI; the rest carry the graphics context for the device ops. The
   shader reads its stack base from the info struct, so no stack arena is
   passed. */
extern "C" __device__ void dispatch(uint64_t pc, uint8_t *mem_base,
                                    uint64_t mhartid, uint64_t mscratch,
                                    uint64_t internal_fb_base,
                                    uint32_t lane_base, uint64_t packed_base,
                                    uint32_t rop_atomic);

/* Single graphics workgroup (VS, or FS in cuda_vs/cuda_vsfs). mscratch is the raw
   GfxVSInfo/GfxFSInfo, mhartid the local thread id, internal_fb_base the per-bin
   ROP target (0 for the VS); the shader self-assigns its stack slice from
   mhartid relative to the info struct's stack_base. */
extern "C" __global__ void aot_sim_gfx(uint64_t pc, uint64_t info_ptr,
                                       uint64_t internal_fb_base,
                                       uint8_t *mem_base) {
  uint32_t local_tid = threadIdx.x + threadIdx.y * blockDim.x +
                       threadIdx.z * (blockDim.x * blockDim.y);
  dispatch(pc, mem_base, local_tid, info_ptr, internal_fb_base, 0, 0, 0);
}

/* Batched vertex path: one CUDA block per workgroup, blockDim.x threads each.
   Each block reads its own GfxVSInfo by blockIdx (mscratch), mhartid is the
   local thread id, and the shader self-assigns its stack from that record's
   stack_base. Tail threads past indices_count return early, mirroring how the
   per-workgroup path bounded the last (partial) workgroup with a smaller block. */
extern "C" __global__ void aot_sim_gfx_vs_batch(uint64_t pc, uint64_t info_base,
                                                uint64_t info_stride,
                                                uint64_t indices_count,
                                                uint8_t *mem_base) {
  uint64_t global = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global >= indices_count) {
    return;
  }
  uint64_t mscratch = info_base + static_cast<uint64_t>(blockIdx.x) * info_stride;
  dispatch(pc, mem_base, threadIdx.x, mscratch, 0, 0, 0, 0);
}

/* Batched fragment path (cuda_full): QUADS_PER_BLOCK quads pack into one
   32-lane warp, quad q owning lanes [4q, 4q+3]. mhartid stays the quad-local
   lane (0..3); each quad's GfxFSInfo carries a disjoint stack_base (baked at
   rasterize time), lane_base re-bases the derivative shuffle, and ROP targets
   the packed framebuffer (atomicMin when rop_atomic, else a serialized RMW). */
extern "C" __global__ void aot_sim_gfx_batch(uint64_t pc, uint64_t info_base,
                                             uint64_t info_stride,
                                             uint32_t num_quads,
                                             uint64_t packed_base,
                                             uint32_t rop_atomic,
                                             uint8_t *mem_base) {
  uint32_t quad_in_block = threadIdx.x >> 2;
  uint32_t lane_in_quad = threadIdx.x & 3u;
  uint32_t global_quad = blockIdx.x * QUADS_PER_BLOCK + quad_in_block;
  if (global_quad >= num_quads) {
    return;
  }
  uint64_t mscratch = info_base + static_cast<uint64_t>(global_quad) * info_stride;
  uint32_t lane_base = threadIdx.x & ~3u;
  dispatch(pc, mem_base, lane_in_quad, mscratch, 0, lane_base, packed_base,
           rop_atomic);
}

}  // namespace cuda
