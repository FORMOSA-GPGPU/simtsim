#ifndef CCBIND_H
#define CCBIND_H

#include <cstdint>

struct Dim3;
namespace cuda {

struct StackRemapper;

void launch_cuda_sim(Dim3 gridDim, Dim3 blockDim, uint64_t pc,
                     uint64_t info_ptr, uint64_t arg_ptr, uint64_t trampoline,
                     uint64_t stack_base, uint64_t stack_size,
                     uint64_t local_mem_base, uint64_t local_mem_size,
                     uint8_t *mem_base, StackRemapper stack_remapper);

void launch_cuda_sim_gfx(Dim3 gridDim, Dim3 blockDim, uint64_t pc,
                         uint64_t info_ptr, uint64_t internal_fb_base,
                         uint8_t *mem_base, StackRemapper stack_remapper);

/* Batched graphics vertex launch: num_workgroups blocks of wg_size threads, one
   block per vertex workgroup. Each block reads its own GfxVSInfo by blockIdx
   (info_base + blockIdx * info_stride); the shader self-assigns its stack from
   that record. Tail threads past indices_count return early. */
void launch_cuda_sim_gfx_vs_batch(uint64_t pc, uint64_t info_base,
                                  uint64_t info_stride, uint32_t num_workgroups,
                                  uint32_t wg_size, uint64_t indices_count,
                                  uint8_t *mem_base,
                                  StackRemapper stack_remapper);

/* Batched graphics fragment launch: num_quads blocks of 4 threads, one block
   per 2x2 quad. ROP targets the packed depth|color framebuffer (packed_base);
   each quad's stack base comes from its GfxFSInfo record (baked at rasterize
   time). rop_atomic selects the one-launch opaque atomicMin; otherwise the ROP
   does a non-atomic depth-test/blend RMW (per-primitive serialized path). */
void launch_cuda_sim_gfx_batch(uint64_t pc, uint64_t info_base,
                               uint64_t info_stride, uint32_t num_quads,
                               uint64_t packed_base, uint32_t rop_atomic,
                               uint8_t *mem_base, StackRemapper stack_remapper);

/* Pack color_base/zs_base (two uint32 buffers) into the packed depth|color
   buffer, and the inverse. 640x480, one thread per pixel. */
void launch_gfx_pack(uint64_t packed_base, uint64_t color_base,
                     uint64_t zs_base, uint8_t *mem_base);
void launch_gfx_resolve(uint64_t packed_base, uint64_t color_base,
                        uint64_t zs_base, uint8_t *mem_base);

/* Native fixed-function binning and rasterization kernels (gfx_raster.cu). */
void launch_gfx_binning(uint64_t prim_count, uint32_t draw_type,
                        uint64_t index_base, uint64_t pos_base,
                        uint64_t viss_base, uint32_t cull_face,
                        uint32_t front_ccw, uint8_t *mem_base);

/* Block-per-primitive binning: one block per primitive, threads parallelize
   over the tile AABB. Byte-identical VisS output to launch_gfx_binning. */
void launch_gfx_binning_block(uint64_t prim_count, uint32_t draw_type,
                              uint64_t index_base, uint64_t pos_base,
                              uint64_t viss_base, uint32_t cull_face,
                              uint32_t front_ccw, uint8_t *mem_base);

void launch_gfx_rasterize(uint64_t prim_id, uint32_t draw_type,
                          uint64_t index_base, uint64_t pos_base,
                          uint64_t viss_base, uint64_t gfxstate_addr,
                          uint64_t quad_info_base, uint32_t info_stride,
                          uint32_t capacity, uint32_t *d_count,
                          uint64_t stack_arena_base, uint8_t *mem_base);

/* Batched rasterization for all primitives in one launch. fill == 0 tallies
   per-primitive quad counts into d_counts; fill != 0 writes GfxFSInfo records
   grouped by primitive at d_base[prim] + per-primitive atomic d_cursor, baking
   each record's stack_base into stack_arena_base's per-quad slice. */
void launch_gfx_rasterize_all(uint64_t prim_count, uint32_t draw_type,
                              uint64_t index_base, uint64_t pos_base,
                              uint64_t viss_base, uint64_t gfxstate_addr,
                              uint64_t quad_info_base, uint32_t info_stride,
                              uint32_t capacity, uint32_t *d_counts,
                              const uint32_t *d_base, uint32_t *d_cursor,
                              uint32_t fill, uint64_t stack_arena_base,
                              uint8_t *mem_base);

void launch_init_wginfo(Dim3 gridDim, uint8_t *mem_base, Dim3 block_dim,
                        int num_threads, uint64_t trampoline, uint64_t arg_ptr,
                        uint64_t info_ptr, uint64_t stack_base,
                        uint64_t stack_size, uint64_t local_mem_base,
                        uint64_t local_mem_size);

}  // namespace cuda

#endif
