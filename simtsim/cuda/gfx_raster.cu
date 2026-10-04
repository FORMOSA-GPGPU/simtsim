#include <cstdint>
#include <cstdio>

#include "ccbind.h"
#include "gfx/types.h"

/* Fixed-function CUDA binning and rasterization, run on the device memory image
   so VS output stays in VRAM. Math is ported verbatim from gfx/util.cc,
   bin_raster_sim.cc and pix_raster_sim.cc to stay bit-identical to the CPU
   path. */

namespace cuda {

namespace {

struct Vec2 {
  float x;
  float y;
};
struct Vec3 {
  float x;
  float y;
  float z;
};

/* Ported from gfx::reverse_bits_in_byte */
__device__ __forceinline__ uint64_t reverse_bits_in_byte(uint64_t n) {
  n = ((n & 0x5555555555555555ull) << 1) | ((n & 0xAAAAAAAAAAAAAAAAull) >> 1);
  n = ((n & 0x3333333333333333ull) << 2) | ((n & 0xCCCCCCCCCCCCCCCCull) >> 2);
  n = ((n & 0x0F0F0F0F0F0F0F0Full) << 4) | ((n & 0xF0F0F0F0F0F0F0F0ull) >> 4);
  return n;
}

/* Ported from gfx::calc_eqn_var. The cross term is evaluated in double so the
   edge functions of two triangles sharing an edge are exactly antisymmetric,
   avoiding one-pixel cracks. */
__device__ __forceinline__ Vec3 calc_eqn_var(Vec2 a, Vec2 b) {
  float var0 = b.y - a.y;
  float var1 = a.x - b.x;
  float var2 = static_cast<float>(static_cast<double>(b.x) * a.y -
                                  static_cast<double>(a.x) * b.y);
  return Vec3{var0, var1, var2};
}

__device__ __forceinline__ float signed_area(const Vec3 eqns[3]) {
  return eqns[0].z + eqns[1].z + eqns[2].z;
}

/* Ported from gfx::cull_triangle */
__device__ __forceinline__ bool cull_triangle(const Vec3 eqns[3],
                                              uint32_t cull_face,
                                              bool front_ccw) {
  float area = signed_area(eqns);
  if (area == 0.0f) {
    return true;
  }
  bool counter_clockwise = area > 0.0f;
  /* GfxCullFace: FRONT=1, BACK=2 */
  uint32_t face = (counter_clockwise == front_ccw) ? 1u : 2u;
  return (face & cull_face) != 0;
}

/* Ported from gfx::normalize_triangle_eqns */
__device__ __forceinline__ void normalize_triangle_eqns(Vec3 eqns[3]) {
  if (signed_area(eqns) < 0.0f) {
    for (int i = 0; i < 3; i++) {
      eqns[i].x = -eqns[i].x;
      eqns[i].y = -eqns[i].y;
      eqns[i].z = -eqns[i].z;
    }
  }
}

__device__ __forceinline__ bool p_in_t(const Vec3 &eqn, Vec2 p) {
  return eqn.x * p.x + eqn.y * p.y + eqn.z >= 0;
}

__device__ __forceinline__ float apply_eqn(const Vec3 &eqn, Vec2 p) {
  return eqn.x * p.x + eqn.y * p.y + eqn.z;
}

/* Ported from gfx::calc_aabb (in tile units, clamped to the render target) */
__device__ __forceinline__ void calc_aabb(int tile_size, const Vec2 t[3],
                                          int xres, int yres, int &min_x,
                                          int &min_y, int &max_x, int &max_y) {
  float fmaxx = fmaxf(t[0].x, fmaxf(t[1].x, t[2].x));
  float fmaxy = fmaxf(t[0].y, fmaxf(t[1].y, t[2].y));
  float fminx = fminf(t[0].x, fminf(t[1].x, t[2].x));
  float fminy = fminf(t[0].y, fminf(t[1].y, t[2].y));
  max_x = static_cast<int>(fmaxx / tile_size);
  max_y = static_cast<int>(fmaxy / tile_size);
  min_x = static_cast<int>(fminx / tile_size);
  min_y = static_cast<int>(fminy / tile_size);
  max_x = min(max_x, xres / tile_size - 1);
  max_y = min(max_y, yres / tile_size - 1);
  min_x = max(min_x, 0);
  min_y = max(min_y, 0);
}

/* Primitive assembly, shared by binning and rasterization. */
__device__ __forceinline__ void primitive_assembly(uint8_t *mem, uint32_t draw_type,
                                                   uint64_t index_base,
                                                   uint64_t prim_id,
                                                   uint32_t idx[3]) {
  /* gfx::DrawType: INDEXED=0, TRIANGLE=1 */
  if (draw_type == 0) {
    uint64_t addr = index_base + prim_id * sizeof(uint32_t) * 3;
    idx[0] = *reinterpret_cast<uint32_t *>(mem + addr + 0);
    idx[1] = *reinterpret_cast<uint32_t *>(mem + addr + 4);
    idx[2] = *reinterpret_cast<uint32_t *>(mem + addr + 8);
  } else {
    idx[0] = static_cast<uint32_t>(prim_id * 3 + 0);
    idx[1] = static_cast<uint32_t>(prim_id * 3 + 1);
    idx[2] = static_cast<uint32_t>(prim_id * 3 + 2);
  }
}

__device__ __forceinline__ Vec2 fetch_pos(uint8_t *mem, uint64_t pos_base,
                                          uint32_t vert_idx) {
  uint64_t addr = pos_base + static_cast<uint64_t>(vert_idx) * 16;
  uint32_t xb = *reinterpret_cast<uint32_t *>(mem + addr + 0);
  uint32_t yb = *reinterpret_cast<uint32_t *>(mem + addr + 4);
  return Vec2{__uint_as_float(xb), __uint_as_float(yb)};
}

}  // namespace

/* Binning: one thread per primitive. Reproduces BinRasterSim::launch_binning,
   writing the five reversed VisS dwords for this primitive. */
__global__ void gfx_binning(uint8_t *mem_base, uint64_t prim_count,
                            uint32_t draw_type, uint64_t index_base,
                            uint64_t pos_base, uint64_t viss_base,
                            uint32_t cull_face, uint32_t front_ccw) {
  uint64_t prim_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (prim_id >= prim_count) {
    return;
  }

  uint32_t idx[3];
  primitive_assembly(mem_base, draw_type, index_base, prim_id, idx);
  Vec2 pos[3];
  for (int t = 0; t < 3; t++) {
    pos[t] = fetch_pos(mem_base, pos_base, idx[t]);
  }

  Vec3 eqns[3];
  eqns[0] = calc_eqn_var(pos[1], pos[2]);
  eqns[1] = calc_eqn_var(pos[2], pos[0]);
  eqns[2] = calc_eqn_var(pos[0], pos[1]);

  uint64_t viss_words[5] = {0, 0, 0, 0, 0};
  if (!cull_triangle(eqns, cull_face, front_ccw != 0)) {
    normalize_triangle_eqns(eqns);
    int min_x, min_y, max_x, max_y;
    calc_aabb(32, pos, 640, 480, min_x, min_y, max_x, max_y);
    for (int y = min_y; y <= max_y; y++) {
      for (int x = min_x; x <= max_x; x++) {
        Vec2 p[4];
        p[0] = Vec2{static_cast<float>(x * 32), static_cast<float>(y * 32)};
        p[1] = Vec2{p[0].x + 32, p[0].y};
        p[2] = Vec2{p[0].x, p[0].y + 32};
        p[3] = Vec2{p[0].x + 32, p[0].y + 32};
        bool bin_res = true;
        for (int e = 0; e < 3; e++) {
          bool res = !p_in_t(eqns[e], p[0]) && !p_in_t(eqns[e], p[1]) &&
                     !p_in_t(eqns[e], p[2]) && !p_in_t(eqns[e], p[3]);
          if (res) {
            bin_res = false;
            break;
          }
        }
        if (bin_res) {
          int bin = y * 20 + x;
          viss_words[bin / 64] |= (1ull << (bin % 64));
        }
      }
    }
  }

  for (int b = 0; b < 5; b++) {
    uint64_t dw = reverse_bits_in_byte(viss_words[b]);
    uint64_t addr = viss_base + (static_cast<uint64_t>(b) + prim_id * 5) * 8;
    *reinterpret_cast<uint64_t *>(mem_base + addr) = dw;
  }
}

/* Binning: one block per primitive. The block's threads parallelize over the
   primitive's tile AABB, so a single fat primitive (e.g. a full-screen quad) is
   no longer serialized on one thread. Thread 0 computes the shared triangle
   setup, the block strides over the AABB tiles, and coverage bits accumulate in
   a shared VisS word via atomicOr. Output is byte-identical to gfx_binning:
   reverse_bits_in_byte is a fixed bit permutation and OR is commutative, so the
   per-tile reversed contributions OR to the same five dwords regardless of
   ordering. */
__global__ void gfx_binning_block(uint8_t *mem_base, uint64_t prim_count,
                                  uint32_t draw_type, uint64_t index_base,
                                  uint64_t pos_base, uint64_t viss_base,
                                  uint32_t cull_face, uint32_t front_ccw) {
  uint64_t prim_id = blockIdx.x;
  if (prim_id >= prim_count) {
    return;
  }

  __shared__ Vec3 s_eqns[3];
  __shared__ int s_aabb[4];
  __shared__ int s_culled;
  __shared__ unsigned long long s_viss[5];

  if (threadIdx.x == 0) {
    uint32_t idx[3];
    primitive_assembly(mem_base, draw_type, index_base, prim_id, idx);
    Vec2 pos[3];
    for (int t = 0; t < 3; t++) {
      pos[t] = fetch_pos(mem_base, pos_base, idx[t]);
    }
    Vec3 eqns[3];
    eqns[0] = calc_eqn_var(pos[1], pos[2]);
    eqns[1] = calc_eqn_var(pos[2], pos[0]);
    eqns[2] = calc_eqn_var(pos[0], pos[1]);
    if (cull_triangle(eqns, cull_face, front_ccw != 0)) {
      s_culled = 1;
    } else {
      s_culled = 0;
      normalize_triangle_eqns(eqns);
      calc_aabb(32, pos, 640, 480, s_aabb[0], s_aabb[1], s_aabb[2], s_aabb[3]);
      for (int e = 0; e < 3; e++) {
        s_eqns[e] = eqns[e];
      }
    }
  }
  for (int b = threadIdx.x; b < 5; b += blockDim.x) {
    s_viss[b] = 0;
  }
  __syncthreads();

  if (!s_culled) {
    int min_x = s_aabb[0];
    int min_y = s_aabb[1];
    int w = s_aabb[2] - min_x + 1;
    int h = s_aabb[3] - min_y + 1;
    int ntiles = w * h;
    for (int ti = threadIdx.x; ti < ntiles; ti += blockDim.x) {
      int x = min_x + ti % w;
      int y = min_y + ti / w;
      Vec2 p[4];
      p[0] = Vec2{static_cast<float>(x * 32), static_cast<float>(y * 32)};
      p[1] = Vec2{p[0].x + 32, p[0].y};
      p[2] = Vec2{p[0].x, p[0].y + 32};
      p[3] = Vec2{p[0].x + 32, p[0].y + 32};
      bool bin_res = true;
      for (int e = 0; e < 3; e++) {
        bool res = !p_in_t(s_eqns[e], p[0]) && !p_in_t(s_eqns[e], p[1]) &&
                   !p_in_t(s_eqns[e], p[2]) && !p_in_t(s_eqns[e], p[3]);
        if (res) {
          bin_res = false;
          break;
        }
      }
      if (bin_res) {
        int bin = y * 20 + x;
        atomicOr(&s_viss[bin / 64], 1ull << (bin % 64));
      }
    }
  }
  __syncthreads();

  for (int b = threadIdx.x; b < 5; b += blockDim.x) {
    uint64_t dw = reverse_bits_in_byte(s_viss[b]);
    uint64_t addr = viss_base + (static_cast<uint64_t>(b) + prim_id * 5) * 8;
    *reinterpret_cast<uint64_t *>(mem_base + addr) = dw;
  }
}

/* Single primitive, one thread per 32x32 bin (PixRasterSim::launch_rasterize):
   append one GfxFSInfo per covered 2x2 quad into quad_info[] via the device
   counter. A primitive's quads hit distinct pixels, so their order is irrelevant. */
__global__ void gfx_rasterize(uint8_t *mem_base, uint64_t prim_id,
                              uint32_t draw_type, uint64_t index_base,
                              uint64_t pos_base, uint64_t viss_base,
                              uint64_t gfxstate_addr, uint64_t quad_info_base,
                              uint32_t info_stride, uint32_t capacity,
                              uint32_t *d_count, uint64_t stack_arena_base) {
  int bin_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (bin_id >= 20 * 15) {
    return;
  }

  /* VisS primitive filter (matches pix_raster_sim.cc) */
  uint64_t viss_addr = viss_base + prim_id * 40 + (bin_id / 64) * 8;
  uint64_t viss = *reinterpret_cast<uint64_t *>(mem_base + viss_addr);
  viss = reverse_bits_in_byte(viss);
  if (!((viss >> (bin_id % 64)) & 1)) {
    return;
  }

  uint32_t idx[3];
  primitive_assembly(mem_base, draw_type, index_base, prim_id, idx);
  Vec2 pos[3];
  for (int t = 0; t < 3; t++) {
    pos[t] = fetch_pos(mem_base, pos_base, idx[t]);
  }

  Vec3 eqns[3];
  eqns[0] = calc_eqn_var(pos[1], pos[2]);
  eqns[1] = calc_eqn_var(pos[2], pos[0]);
  eqns[2] = calc_eqn_var(pos[0], pos[1]);
  normalize_triangle_eqns(eqns);
  float area_inverse = 1.0f / (eqns[0].z + eqns[1].z + eqns[2].z);

  int min_x, min_y, max_x, max_y;
  calc_aabb(2, pos, 640, 480, min_x, min_y, max_x, max_y);

  int bmin_x = (bin_id % 20) * (32 / 2);
  int bmin_y = (bin_id / 20) * (32 / 2);
  int bmax_x = bmin_x + (32 / 2) - 1;
  int bmax_y = bmin_y + (32 / 2) - 1;
  bmin_x = max(min_x, bmin_x);
  bmin_y = max(min_y, bmin_y);
  bmax_x = min(max_x, bmax_x);
  bmax_y = min(max_y, bmax_y);

  for (int y = bmin_y; y <= bmax_y; y++) {
    for (int x = bmin_x; x <= bmax_x; x++) {
      Vec2 p[4];
      p[0] = Vec2{x * 2 + 0.5f, y * 2 + 0.5f};
      p[1] = Vec2{p[0].x + 1, p[0].y};
      p[2] = Vec2{p[0].x, p[0].y + 1};
      p[3] = Vec2{p[0].x + 1, p[0].y + 1};

      bool pm[4] = {true, true, true, true};
      for (int e = 0; e < 3; e++) {
        pm[0] = pm[0] && p_in_t(eqns[e], p[0]);
        pm[1] = pm[1] && p_in_t(eqns[e], p[1]);
        pm[2] = pm[2] && p_in_t(eqns[e], p[2]);
        pm[3] = pm[3] && p_in_t(eqns[e], p[3]);
      }
      if (!(pm[0] || pm[1] || pm[2] || pm[3])) {
        continue;
      }

      uint32_t slot = atomicAdd(d_count, 1u);
      if (slot >= capacity) {
        continue;
      }
      gfx::GfxFSInfo *fi = reinterpret_cast<gfx::GfxFSInfo *>(
          mem_base + quad_info_base + static_cast<uint64_t>(slot) * info_stride);
      fi->gfx_state_addr = gfxstate_addr;
      /* This path launches one quad at a time, so a single slice is enough. */
      fi->stack_base = stack_arena_base + gfx::kGfxQuadStackBytes;
      fi->bin_id = static_cast<uint32_t>(bin_id);
      fi->quad_id = static_cast<uint32_t>(y * 640 / 2 + x);
      fi->pix_mask[0] = pm[0];
      fi->pix_mask[1] = pm[1];
      fi->pix_mask[2] = pm[2];
      fi->pix_mask[3] = pm[3];
      fi->vert_idx[0] = idx[0];
      fi->vert_idx[1] = idx[1];
      fi->vert_idx[2] = idx[2];
      for (int i = 0; i < 4; i++) {
        fi->bary_coord[i][0] = apply_eqn(eqns[0], p[i]) * area_inverse;
        fi->bary_coord[i][1] = apply_eqn(eqns[1], p[i]) * area_inverse;
        fi->bary_coord[i][2] = apply_eqn(eqns[2], p[i]) * area_inverse;
      }
    }
  }
}

/* All primitives in one launch; threads cover the 20x15 bin grid per primitive
   (grid-strided over blockIdx.y). fill == 0 tallies covered quads into
   d_counts[prim_id]; fill != 0 writes one GfxFSInfo per quad into quad_info[] at
   d_base[prim_id] + a per-primitive atomic cursor, giving each primitive a
   contiguous slice. Coverage math matches gfx_rasterize. */
__global__ void gfx_rasterize_all(uint8_t *mem_base, uint64_t prim_count,
                                  uint32_t draw_type, uint64_t index_base,
                                  uint64_t pos_base, uint64_t viss_base,
                                  uint64_t gfxstate_addr, uint64_t quad_info_base,
                                  uint32_t info_stride, uint32_t capacity,
                                  uint32_t *d_counts, const uint32_t *d_base,
                                  uint32_t *d_cursor, uint32_t fill,
                                  uint64_t stack_arena_base) {
  int bin_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (bin_id >= 20 * 15) {
    return;
  }

  for (uint64_t prim_id = blockIdx.y; prim_id < prim_count;
       prim_id += gridDim.y) {
    /* VisS primitive filter (matches pix_raster_sim.cc) */
    uint64_t viss_addr = viss_base + prim_id * 40 + (bin_id / 64) * 8;
    uint64_t viss = *reinterpret_cast<uint64_t *>(mem_base + viss_addr);
    viss = reverse_bits_in_byte(viss);
    if (!((viss >> (bin_id % 64)) & 1)) {
      continue;
    }

    uint32_t idx[3];
    primitive_assembly(mem_base, draw_type, index_base, prim_id, idx);
    Vec2 pos[3];
    for (int t = 0; t < 3; t++) {
      pos[t] = fetch_pos(mem_base, pos_base, idx[t]);
    }

    Vec3 eqns[3];
    eqns[0] = calc_eqn_var(pos[1], pos[2]);
    eqns[1] = calc_eqn_var(pos[2], pos[0]);
    eqns[2] = calc_eqn_var(pos[0], pos[1]);
    normalize_triangle_eqns(eqns);
    float area_inverse = 1.0f / (eqns[0].z + eqns[1].z + eqns[2].z);

    int min_x, min_y, max_x, max_y;
    calc_aabb(2, pos, 640, 480, min_x, min_y, max_x, max_y);

    int bmin_x = (bin_id % 20) * (32 / 2);
    int bmin_y = (bin_id / 20) * (32 / 2);
    int bmax_x = bmin_x + (32 / 2) - 1;
    int bmax_y = bmin_y + (32 / 2) - 1;
    bmin_x = max(min_x, bmin_x);
    bmin_y = max(min_y, bmin_y);
    bmax_x = min(max_x, bmax_x);
    bmax_y = min(max_y, bmax_y);

    for (int y = bmin_y; y <= bmax_y; y++) {
      for (int x = bmin_x; x <= bmax_x; x++) {
        Vec2 p[4];
        p[0] = Vec2{x * 2 + 0.5f, y * 2 + 0.5f};
        p[1] = Vec2{p[0].x + 1, p[0].y};
        p[2] = Vec2{p[0].x, p[0].y + 1};
        p[3] = Vec2{p[0].x + 1, p[0].y + 1};

        bool pm[4] = {true, true, true, true};
        for (int e = 0; e < 3; e++) {
          pm[0] = pm[0] && p_in_t(eqns[e], p[0]);
          pm[1] = pm[1] && p_in_t(eqns[e], p[1]);
          pm[2] = pm[2] && p_in_t(eqns[e], p[2]);
          pm[3] = pm[3] && p_in_t(eqns[e], p[3]);
        }
        if (!(pm[0] || pm[1] || pm[2] || pm[3])) {
          continue;
        }

        if (fill == 0) {
          atomicAdd(&d_counts[prim_id], 1u);
          continue;
        }

        uint32_t local = atomicAdd(&d_cursor[prim_id], 1u);
        uint32_t slot = d_base[prim_id] + local;
        if (slot >= capacity) {
          continue;
        }
        gfx::GfxFSInfo *fi = reinterpret_cast<gfx::GfxFSInfo *>(
            mem_base + quad_info_base +
            static_cast<uint64_t>(slot) * info_stride);
        fi->gfx_state_addr = gfxstate_addr;
        /* Each quad's arena slice is its global slot, so quads that run
           concurrently never share a stack: the per-primitive launches address
           a primitive's contiguous slot range, and the one-launch opaque path
           runs every slot at once. stack_base is the slice top since the shader
           grows the stack down. */
        fi->stack_base = stack_arena_base +
                         (static_cast<uint64_t>(slot) + 1) *
                             gfx::kGfxQuadStackBytes;
        fi->bin_id = static_cast<uint32_t>(bin_id);
        fi->quad_id = static_cast<uint32_t>(y * 640 / 2 + x);
        fi->pix_mask[0] = pm[0];
        fi->pix_mask[1] = pm[1];
        fi->pix_mask[2] = pm[2];
        fi->pix_mask[3] = pm[3];
        fi->vert_idx[0] = idx[0];
        fi->vert_idx[1] = idx[1];
        fi->vert_idx[2] = idx[2];
        for (int i = 0; i < 4; i++) {
          fi->bary_coord[i][0] = apply_eqn(eqns[0], p[i]) * area_inverse;
          fi->bary_coord[i][1] = apply_eqn(eqns[1], p[i]) * area_inverse;
          fi->bary_coord[i][2] = apply_eqn(eqns[2], p[i]) * area_inverse;
        }
      }
    }
  }
}

void launch_gfx_binning(uint64_t prim_count, uint32_t draw_type,
                        uint64_t index_base, uint64_t pos_base,
                        uint64_t viss_base, uint32_t cull_face,
                        uint32_t front_ccw, uint8_t *mem_base) {
  if (prim_count == 0) {
    return;
  }
  uint32_t threads = 64;
  uint32_t blocks = static_cast<uint32_t>((prim_count + threads - 1) / threads);
  gfx_binning<<<blocks, threads>>>(mem_base, prim_count, draw_type, index_base,
                                   pos_base, viss_base, cull_face, front_ccw);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_binning failed: %s\n", cudaGetErrorString(err));
  }
}

/* Block-per-primitive variant: one block per primitive, threads parallelize
   over the tile AABB. Single launch, so the many-small-primitive case keeps one
   launch while a fat primitive's tiles run in parallel. */
void launch_gfx_binning_block(uint64_t prim_count, uint32_t draw_type,
                              uint64_t index_base, uint64_t pos_base,
                              uint64_t viss_base, uint32_t cull_face,
                              uint32_t front_ccw, uint8_t *mem_base) {
  if (prim_count == 0) {
    return;
  }
  uint32_t threads = 64;
  uint32_t blocks = static_cast<uint32_t>(prim_count);
  gfx_binning_block<<<blocks, threads>>>(mem_base, prim_count, draw_type,
                                         index_base, pos_base, viss_base,
                                         cull_face, front_ccw);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_binning_block failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_gfx_rasterize(uint64_t prim_id, uint32_t draw_type,
                          uint64_t index_base, uint64_t pos_base,
                          uint64_t viss_base, uint64_t gfxstate_addr,
                          uint64_t quad_info_base, uint32_t info_stride,
                          uint32_t capacity, uint32_t *d_count,
                          uint64_t stack_arena_base, uint8_t *mem_base) {
  uint32_t threads = 64;
  uint32_t blocks = (20 * 15 + threads - 1) / threads;
  gfx_rasterize<<<blocks, threads>>>(mem_base, prim_id, draw_type, index_base,
                                     pos_base, viss_base, gfxstate_addr,
                                     quad_info_base, info_stride, capacity,
                                     d_count, stack_arena_base);
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_rasterize failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_gfx_rasterize_all(uint64_t prim_count, uint32_t draw_type,
                              uint64_t index_base, uint64_t pos_base,
                              uint64_t viss_base, uint64_t gfxstate_addr,
                              uint64_t quad_info_base, uint32_t info_stride,
                              uint32_t capacity, uint32_t *d_counts,
                              const uint32_t *d_base, uint32_t *d_cursor,
                              uint32_t fill, uint64_t stack_arena_base,
                              uint8_t *mem_base) {
  if (prim_count == 0) {
    return;
  }
  uint32_t threads = 64;
  /* gridDim.y is capped at 65535; the kernel grid-strides over primitives. */
  uint32_t prim_grid = prim_count < 65535 ? static_cast<uint32_t>(prim_count)
                                          : 65535u;
  dim3 blocks = {(20 * 15 + threads - 1) / threads, prim_grid, 1};
  dim3 block_dim = {threads, 1, 1};
  gfx_rasterize_all<<<blocks, block_dim>>>(
      mem_base, prim_count, draw_type, index_base, pos_base, viss_base,
      gfxstate_addr, quad_info_base, info_stride, capacity, d_counts, d_base,
      d_cursor, fill, stack_arena_base);
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_rasterize_all failed: %s\n", cudaGetErrorString(err));
  }
}

/* Pack the two uint32 framebuffers into the unified depth|color buffer used by
   the one-launch opaque path; resolve is the inverse. Layout matches the ROP:
   depth in the high 32 bits, color in the low 32 bits. */
__global__ void gfx_pack(uint8_t *mem_base, uint64_t packed_base,
                         uint64_t color_base, uint64_t zs_base) {
  uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (pix >= 640 * 480) {
    return;
  }
  uint32_t color =
      *reinterpret_cast<uint32_t *>(mem_base + color_base + pix * 4);
  uint32_t zs = *reinterpret_cast<uint32_t *>(mem_base + zs_base + pix * 4);
  *reinterpret_cast<uint64_t *>(mem_base + packed_base + pix * 8) =
      (static_cast<uint64_t>(zs) << 32) | color;
}

__global__ void gfx_resolve(uint8_t *mem_base, uint64_t packed_base,
                            uint64_t color_base, uint64_t zs_base) {
  uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (pix >= 640 * 480) {
    return;
  }
  uint64_t packed =
      *reinterpret_cast<uint64_t *>(mem_base + packed_base + pix * 8);
  *reinterpret_cast<uint32_t *>(mem_base + color_base + pix * 4) =
      static_cast<uint32_t>(packed);
  *reinterpret_cast<uint32_t *>(mem_base + zs_base + pix * 4) =
      static_cast<uint32_t>(packed >> 32);
}

void launch_gfx_pack(uint64_t packed_base, uint64_t color_base,
                     uint64_t zs_base, uint8_t *mem_base) {
  uint32_t threads = 256;
  uint32_t blocks = (640 * 480 + threads - 1) / threads;
  gfx_pack<<<blocks, threads>>>(mem_base, packed_base, color_base, zs_base);
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_pack failed: %s\n", cudaGetErrorString(err));
  }
}

void launch_gfx_resolve(uint64_t packed_base, uint64_t color_base,
                        uint64_t zs_base, uint8_t *mem_base) {
  uint32_t threads = 256;
  uint32_t blocks = (640 * 480 + threads - 1) / threads;
  gfx_resolve<<<blocks, threads>>>(mem_base, packed_base, color_base, zs_base);
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "gfx_resolve failed: %s\n", cudaGetErrorString(err));
  }
}

}  // namespace cuda
