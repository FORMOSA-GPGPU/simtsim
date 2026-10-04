#pragma once

#include <array>
#include <cstdint>

#include "gfx/types.h"
#include "if_mem.h"
#include "if_tex.h"

namespace gfx {

class TextureSim : public IF_TEX {
 public:
  explicit TextureSim(IF_MEM *mem_if);
  void setup(uint8_t tex_idx, const TexState *state);
  uint32_t tex_sample(uint8_t tex_idx, uint32_t u, uint32_t v,
                      uint32_t lod) override;

 private:
  IF_MEM *mem_if_;

  static float wrap_helper(GfxTexWrap mode, float val);
  static uint64_t addr_gen(GfxTexFormat format, uint32_t width, uint32_t height,
                           uint32_t u, uint32_t v);
  std::array<TexState, 8> tex_state_;
};

}  // namespace gfx
