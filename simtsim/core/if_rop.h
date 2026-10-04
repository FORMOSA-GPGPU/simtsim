#pragma once

#include <cstdint>

struct IF_ROP {
  virtual void rop_submit(uint32_t pos, uint32_t depth, uint32_t color) = 0;
};
