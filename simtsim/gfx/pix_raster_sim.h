#pragma once

#include <cstdint>
#include <functional>
#include <glm/glm.hpp>

#include "gfx/types.h"
#include "if_mem.h"
#include "simt.h"

namespace gfx {

class PixRasterSim {
 public:
  explicit PixRasterSim(USCSimBase *usc, IF_MEM *mem_if, bool bench);

  void setup(DrawType draw_type, uint64_t index_base, uint64_t pos_base,
             uint64_t viss_base, uint64_t gfxtate_addr, uint64_t fs_stack_base);

  void launch_rasterize(uint64_t prim_count, uint64_t bin_id,
                        uint64_t info_addr, uint64_t fs_entry);

  /* Override how each fragment quad is dispatched. When set, the quad's
     GfxFSInfo is already written at info_addr; the callback is responsible for
     running the fragment shader (e.g. on the GPU backend). */
  void set_fragment_launcher(
      std::function<void(uint64_t fs_entry, uint64_t info_addr)> launcher);

  /* Per-quad fragment-shader dispatch time accumulated during launch_rasterize,
     letting the caller derive the fixed-function raster time by subtraction.
     Nanoseconds; reset before a draw, read after. */
  void reset_shader_timer();
  uint64_t shader_ns() const;

 private:
  USCSimBase *usc_;
  IF_MEM *mem_if_;
  std::function<void(uint64_t fs_entry, uint64_t info_addr)> fragment_launcher_;

  DrawType draw_type_;
  uint64_t index_base_;
  uint64_t pos_base_;
  uint64_t viss_base_;
  uint64_t gfxtate_addr_;
  /* Fragment-shader stack top; FS runs quads serially so one slice suffices. */
  uint64_t fs_stack_base_;

  glm::ivec3 primitive_assembly(uint64_t prim_id);

  uint64_t shader_ns_ = 0;
  bool bench_;
};

}  // namespace gfx
