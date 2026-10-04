#pragma once

#include <cstdint>
#include <glm/glm.hpp>

#include "gfx/types.h"
#include "if_mem.h"

namespace gfx {
class BinRasterSim {
 public:
  explicit BinRasterSim(IF_MEM *mem_if);

  void setup(DrawType draw_type, uint64_t index_base, uint64_t pos_base,
             uint64_t viss_base, GfxCullFace cull_face, bool front_ccw);
  /* CSR values are passed as arguments */
  void launch_binning(uint64_t prim_count);

 private:
  IF_MEM *mem_if_;
  DrawType draw_type_;
  uint64_t index_base_;
  uint64_t pos_base_;
  uint64_t viss_base_;
  GfxCullFace cull_face_;
  bool front_ccw_;

  glm::ivec3 primitive_assembly(uint64_t prim_id);
};

}  // namespace gfx
