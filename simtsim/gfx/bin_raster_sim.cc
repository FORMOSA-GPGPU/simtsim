#include "bin_raster_sim.h"

#include <fmt/core.h>

#include <array>
#include <bit>
#include <bitset>
#include <glm/glm.hpp>

#include "util.h"

using std::bit_cast;

namespace gfx {
BinRasterSim::BinRasterSim(IF_MEM *mem_if) : mem_if_(mem_if) {}

static uint64_t get_viss_64bit(const std::bitset<320> &viss, int dw) {
  constexpr std::bitset<320> mask64(-1LL);
  return (viss >> (64 * dw) & mask64).to_ulong();
}

void BinRasterSim::setup(DrawType draw_type, uint64_t index_base,
                         uint64_t pos_base, uint64_t viss_base,
                         GfxCullFace cull_face, bool front_ccw) {
  draw_type_ = draw_type;
  index_base_ = index_base;
  pos_base_ = pos_base;
  viss_base_ = viss_base;
  cull_face_ = cull_face;
  front_ccw_ = front_ccw;
}

glm::ivec3 BinRasterSim::primitive_assembly(uint64_t prim_id) {
  glm::ivec3 prim_idx;
  switch (draw_type_) {
    case DrawType::TRIANGLE: {
      prim_idx[0] = prim_id * 3 + 0;
      prim_idx[1] = prim_id * 3 + 1;
      prim_idx[2] = prim_id * 3 + 2;
      break;
    }
    case DrawType::INDEXED: {
      uint64_t prim_id_addr = index_base_ + prim_id * sizeof(uint32_t) * 3;
      prim_idx[0] = mem_if_->lwu(prim_id_addr + 0);
      prim_idx[1] = mem_if_->lwu(prim_id_addr + 4);
      prim_idx[2] = mem_if_->lwu(prim_id_addr + 8);
      break;
    }
    default:
      fmt::print("Draw type %d not implemented\n",
                 static_cast<int>(draw_type_));
      exit(1);
      break;
  }
  return prim_idx;
}

void BinRasterSim::launch_binning(uint64_t prim_count) {
  for (uint64_t prim_id = 0; prim_id < prim_count; prim_id++) {
    /* Primitive Assembly */
    glm::ivec3 prim_idx = primitive_assembly(prim_id);

    /* Fetch position (x, y) */
    std::array<glm::vec2, 3> pos;
    for (int t = 0; t < 3; t++) {
      /* 16 = sizeof(vec4), ignore z, w */
      pos[t] = glm::vec2(bit_cast<float>(static_cast<uint32_t>(
                             mem_if_->lwu(pos_base_ + prim_idx[t] * 16 + 0))),
                         bit_cast<float>(static_cast<uint32_t>(
                             mem_if_->lwu(pos_base_ + prim_idx[t] * 16 + 4))));
    }

    /* Triangle setup */
    std::array<glm::vec3, 3> eqns;
    eqns[0] = calc_eqn_var(pos[1], pos[2]);
    eqns[1] = calc_eqn_var(pos[2], pos[0]);
    eqns[2] = calc_eqn_var(pos[0], pos[1]);

    /* 300 + 4, the extra 4 aligns memory to 1 byte */
    std::bitset<320> viss;
    viss.reset();
    if (!cull_triangle(eqns, cull_face_, front_ccw_)) {
      normalize_triangle_eqns(eqns);
      std::array<glm::ivec2, 2> aabb = calc_aabb(32, pos, 640, 480);

      /* Scanline binning */
      for (int y = aabb[0].y; y <= aabb[1].y; y++) {
        for (int x = aabb[0].x; x <= aabb[1].x; x++) {
          std::array<glm::vec2, 4> p;
          p[0] = glm::vec2(x * 32, y * 32);
          p[1] = p[0] + glm::vec2(32, 0);
          p[2] = p[0] + glm::vec2(0, 32);
          p[3] = p[0] + glm::vec2(32, 32);

          auto bin_res = true;
          for (auto &eqn : eqns) {
            auto res = true;
            res &= !p_in_t(eqn, p[0]);
            res &= !p_in_t(eqn, p[1]);
            res &= !p_in_t(eqn, p[2]);
            res &= !p_in_t(eqn, p[3]);
            if (res) {
              bin_res = false;
              break;
            }
          }
          /* 640 / 32 = 20 */
          viss[y * 20 + x] = bin_res;
        }
      }
    }

    /* Write Viss result */
    auto dwcount = viss.size() / 64;
    for (int b = 0; b < dwcount; b++) {
      /* Reverse the bits just to conform with previous testbenches */
      uint64_t dw = reverse_bits_in_byte(get_viss_64bit(viss, b));
      mem_if_->sd(viss_base_ + (b + prim_id * dwcount) * sizeof(dw), dw);
    }
  }
  return;
}

}  // namespace gfx
