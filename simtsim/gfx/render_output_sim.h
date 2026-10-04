#pragma once

#include <cstdint>

#include "if_mem.h"

namespace gfx {
class RenderOutputSim {
 public:
  explicit RenderOutputSim(IF_MEM *mem_if);

  void setup(uint64_t internal_fb_base, bool depth_test_enable,
             bool blend_enable);
  void submit(uint32_t pos, uint32_t depth, uint32_t color);

 private:
  uint64_t calc_tile_pix_id(uint32_t x, uint32_t y);
  uint32_t blend_color(uint32_t src, uint32_t dst);
  IF_MEM *mem_if_;

  uint64_t internal_fb_base_;
  bool depth_test_enable_;
  bool blend_enable_;
};
}  // namespace gfx
