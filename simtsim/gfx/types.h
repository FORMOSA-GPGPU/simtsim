#pragma once

#include <cstdint>

namespace gfx {
enum class DrawType {
  INDEXED,
  TRIANGLE,
  STRIP,
  FAN,
};

enum class GfxCullFace : uint32_t {
  NONE = 0,
  FRONT = 1,
  BACK = 2,
  FRONT_AND_BACK = 3,
};

struct GfxLayout {
  uint64_t base;
  uint64_t stride;
};

enum class GfxTexFormat {
  GFX_TEX_RGBA8,
};

enum class GfxTexFilter {
  GFX_FILTER_NEAREST,
  GFX_FILTER_LINEAR,
};

enum class GfxTexWrap {
  GFX_WRAP_REPEAT,
  GFX_WRAP_CLAMP_TO_EDGE,
  GFX_WRAP_CLAMP_TO_BORDER,
  GFX_WRAP_MIRRORED_REPEAT,
  GFX_WRAP_MIRROR_CLAMP_TO_EDGE,
};

struct TexState {
  uint64_t base;
  uint32_t width;
  uint32_t height;
  GfxTexFormat format;
  GfxTexFilter min_filter;
  GfxTexFilter mag_filter;
  GfxTexWrap wrap_u;
  GfxTexWrap wrap_v;
};

struct GfxState {
  struct GfxLayout vert_attrib_generic[16];
  struct GfxLayout varying_slot_pos[1];
  struct GfxLayout varying_slot_psize[1];
  struct GfxLayout varying_slot_var[32];
  struct GfxLayout frag_result_data[8];
  struct TexState tex_state[8];
  float viewport_scale[3];
  float viewport_offset[3];
  uint64_t ubo_base[16];
  uint64_t VisS_base;
  GfxCullFace cull_face;
  uint32_t front_ccw;
  uint32_t depth_test_enable;
  uint32_t blend_enable;
};

/* Per-thread shader stack slice; sp = stack_base - (mhartid << 8). */
static constexpr uint64_t kGfxThreadStackBytes = 0x100;
/* A fragment quad is 4 lanes, so one quad owns 4 thread slices. */
static constexpr uint64_t kGfxQuadStackBytes = 4 * kGfxThreadStackBytes;
/* A vertex workgroup is 256 threads. */
static constexpr uint64_t kGfxVsWgStackBytes = 256 * kGfxThreadStackBytes;

/* Both info structs carry stack_base at the same byte offset (8) so the shared
   shader startup can read it from a single fixed offset. */
struct GfxVSInfo {
  uint64_t gfx_state_addr;
  uint64_t stack_base;
  uint32_t wg_id;
  uint32_t wg_size;
};

struct GfxFSInfo {
  uint64_t gfx_state_addr;
  uint64_t stack_base;
  uint32_t bin_id;
  uint32_t quad_id;
  bool pix_mask[4];
  uint32_t vert_idx[3];
  float bary_coord[4][3];
};
}  // namespace gfx
