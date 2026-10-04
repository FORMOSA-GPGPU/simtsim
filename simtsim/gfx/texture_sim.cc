#include "texture_sim.h"

#include <algorithm>
#include <bit>
#include <cassert>

#include "fmt/core.h"

namespace gfx {

using std::bit_cast;

TextureSim::TextureSim(IF_MEM *mem_if) : mem_if_(mem_if) {}

void TextureSim::setup(uint8_t tex_idx, const TexState *state) {
  tex_state_[tex_idx] = *state;
}

float TextureSim::wrap_helper(GfxTexWrap mode, float val) {
  switch (mode) {
    case GfxTexWrap::GFX_WRAP_REPEAT:
      return val - std::floor(val);
    case GfxTexWrap::GFX_WRAP_CLAMP_TO_EDGE:
      return std::max(0.0f, std::min(1.0f, val));
    case GfxTexWrap::GFX_WRAP_MIRRORED_REPEAT: {
      float abs = std::abs(val);
      int integer = static_cast<int>(abs);
      float frac = abs - std::floor(abs);
      return integer % 2 == 0 ? frac : (1.0f - frac);
    }
    case GfxTexWrap::GFX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return std::max(0.0f, std::min(1.0f, std::abs(val)));
    default:
      fmt::print("Unsupported texture wrapping mode\n");
      abort();
  }
}

uint64_t TextureSim::addr_gen(GfxTexFormat format, uint32_t width,
                              uint32_t height, uint32_t u, uint32_t v) {
  assert(u >= 0 && u < width);
  assert(v >= 0 && v < height);
  size_t stride = 0;
  switch (format) {
    case GfxTexFormat::GFX_TEX_RGBA8:
      stride = 4;
      break;
    default:
      fmt::print("Unsupported texture format\n");
      abort();
  }
  return (v * width + u) * stride;
}

/* One function for each filtering mode will make the code better structured */
/* u, v is normalized coordinate [0.0, 1.0] */
uint32_t TextureSim::tex_sample(uint8_t tex_idx, uint32_t u, uint32_t v,
                                uint32_t lod) {
  assert(tex_idx >= 0 && tex_idx < 8);

  const auto *tstate = &tex_state_[tex_idx];
  assert(tstate->mag_filter == GfxTexFilter::GFX_FILTER_NEAREST);

  float f_u = bit_cast<float>(u);
  float f_v = bit_cast<float>(v);
  /* coordinate wrapping */
  float wrapped_u = wrap_helper(tstate->wrap_u, f_u);
  float wrapped_v = wrap_helper(tstate->wrap_v, f_v);
  /* Map u,v to texture coordinate (multiply width/height) */
  uint32_t mapped_u = wrapped_u * tstate->width;
  uint32_t mapped_v = wrapped_v * tstate->height;

  uint64_t base = tstate->base;
  uint64_t addr = base + addr_gen(tstate->format, tstate->width, tstate->height,
                                  mapped_u, mapped_v);

  /* Fetch color */
  return mem_if_->lwu(addr);
}

}  // namespace gfx
