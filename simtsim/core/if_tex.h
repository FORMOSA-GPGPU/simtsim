#pragma once

#include <cstdint>

struct IF_TEX {
  virtual uint32_t tex_sample(uint8_t tex_idx, uint32_t u, uint32_t v,
                              uint32_t lod) = 0;
};
