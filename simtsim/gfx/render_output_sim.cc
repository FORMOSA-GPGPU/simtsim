#include "render_output_sim.h"

#include <bit>
#include <cassert>

#include "if_mem.h"

using std::bit_cast;

namespace gfx {
RenderOutputSim::RenderOutputSim(IF_MEM *mem_if) : mem_if_(mem_if) {}

void RenderOutputSim::setup(uint64_t internal_fb_base, bool depth_test_enable,
                            bool blend_enable) {
  internal_fb_base_ = internal_fb_base;
  depth_test_enable_ = depth_test_enable;
  blend_enable_ = blend_enable;
}

/* Fixed size 32x32 tile */
uint64_t RenderOutputSim::calc_tile_pix_id(uint32_t x, uint32_t y) {
  x %= 32;
  y %= 32;
  return y * 32 + x;
}

uint32_t RenderOutputSim::blend_color(uint32_t src, uint32_t dst) {
  uint32_t src_alpha = src >> 24;
  uint32_t dst_factor = 255 - src_alpha;
  uint32_t result = 0xff000000;
  for (int shift = 0; shift < 24; shift += 8) {
    uint32_t src_channel = (src >> shift) & 0xff;
    uint32_t dst_channel = (dst >> shift) & 0xff;
    uint32_t channel =
        (src_channel * src_alpha + dst_channel * dst_factor + 127) / 255;
    result |= channel << shift;
  }
  return result;
}

void RenderOutputSim::submit(uint32_t pos, uint32_t depth, uint32_t color) {
  uint32_t x = (pos >> 16) & 0xffff;
  uint32_t y = (pos >> 0) & 0xffff;
  assert(x < 640 && y < 480);
  uint64_t tile_pix_id = calc_tile_pix_id(x, y);

  /* Read framebuffer value */
  uint64_t fb_val =
      mem_if_->ld(internal_fb_base_ + tile_pix_id * sizeof(uint64_t));
  float fb_depth =
      bit_cast<float>(static_cast<uint32_t>((fb_val >> 32) & 0xffffffff));
  float fdepth = bit_cast<float>(depth);
  /* Compare (Depth test)*/
  if (depth_test_enable_ && fdepth >= fb_depth) {
    return;
  }
  uint32_t output_color = color;
  if (blend_enable_) {
    output_color = blend_color(color, static_cast<uint32_t>(fb_val));
  }
  /* Update framebuffer if valid */
  uint32_t output_depth = depth_test_enable_
                              ? bit_cast<uint32_t>(fdepth)
                              : static_cast<uint32_t>(fb_val >> 32);
  uint64_t new_fb_val =
      static_cast<uint64_t>(output_depth) << 32 | output_color;
  /* Store to bin local framebuffer */
  mem_if_->sd(internal_fb_base_ + tile_pix_id * sizeof(uint64_t), new_fb_val);
  return;
}

}  // namespace gfx
