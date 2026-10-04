#include "pix_raster_sim.h"

#include <fmt/core.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <functional>
#include <glm/glm.hpp>
#include <numeric>

#include "util.h"

using std::bit_cast;

namespace gfx {

PixRasterSim::PixRasterSim(USCSimBase *usc, IF_MEM *mem_if, bool bench)
    : usc_(usc), mem_if_(mem_if), bench_(bench) {}

void PixRasterSim::set_fragment_launcher(
    std::function<void(uint64_t fs_entry, uint64_t info_addr)> launcher) {
  fragment_launcher_ = std::move(launcher);
}

void PixRasterSim::reset_shader_timer() { shader_ns_ = 0; }

uint64_t PixRasterSim::shader_ns() const { return shader_ns_; }

void PixRasterSim::setup(DrawType draw_type, uint64_t index_base,
                         uint64_t pos_base, uint64_t viss_base,
                         uint64_t gfxtate_addr, uint64_t fs_stack_base) {
  draw_type_ = draw_type;
  index_base_ = index_base;
  pos_base_ = pos_base;
  viss_base_ = viss_base;
  gfxtate_addr_ = gfxtate_addr;
  fs_stack_base_ = fs_stack_base;
}

glm::ivec3 PixRasterSim::primitive_assembly(uint64_t prim_id) {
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

void PixRasterSim::launch_rasterize(uint64_t prim_count, uint64_t bin_id,
                                    uint64_t info_addr, uint64_t fs_entry) {
  for (uint64_t prim_id = 0; prim_id < prim_count; prim_id++) {
    /* Primitve filter */
    uint64_t viss_addr = viss_base_ + prim_id * 40 + bin_id / 64 * 8;
    uint64_t viss = mem_if_->ld(viss_addr);
    viss = reverse_bits_in_byte(viss);
    bool res = (viss >> (bin_id % 64)) & 1;
    if (!res) {
      continue;
    }
    /* Primitive assembly */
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
    std::array<glm::ivec2, 2> aabb;
    float area_inverse;
    eqns[0] = calc_eqn_var(pos[1], pos[2]);
    eqns[1] = calc_eqn_var(pos[2], pos[0]);
    eqns[2] = calc_eqn_var(pos[0], pos[1]);
    normalize_triangle_eqns(eqns);
    /* Tile is now 2x2 quad */
    area_inverse = 1 / (eqns[0][2] + eqns[1][2] + eqns[2][2]);
    aabb = calc_aabb(2, pos, 640, 480);

    /* Scanline rasterize */
    int min_x = (bin_id % 20) * (32 / 2);
    int min_y = (bin_id / 20) * (32 / 2);
    int max_x = min_x + (32 / 2) - 1;
    int max_y = min_y + (32 / 2) - 1;
    min_x = std::max(aabb[0].x, min_x);
    min_y = std::max(aabb[0].y, min_y);
    max_x = std::min(aabb[1].x, max_x);
    max_y = std::min(aabb[1].y, max_y);
    for (int y = min_y; y <= max_y; y++) {
      for (int x = min_x; x <= max_x; x++) {
        std::array<glm::vec2, 4> p;
        p[0] = glm::vec2(x * 2 + 0.5, y * 2 + 0.5);
        p[1] = p[0] + glm::vec2(1, 0);
        p[2] = p[0] + glm::vec2(0, 1);
        p[3] = p[0] + glm::vec2(1, 1);

        std::array<bool, 4> p_result = {true, true, true, true};
        for (auto &eqn : eqns) {
          p_result[0] &= p_in_t(eqn, p[0]);
          p_result[1] &= p_in_t(eqn, p[1]);
          p_result[2] &= p_in_t(eqn, p[2]);
          p_result[3] &= p_in_t(eqn, p[3]);
        }
        auto quad_res = std::reduce(p_result.begin(), p_result.end(), false,
                                    std::logical_or<bool>{});
        /* Reject the quad if no point in triangle */
        if (!quad_res) {
          continue;
        }

        std::array<glm::vec3, 4> bary_coord;
        for (int i = 0; i < 4; i++) {
          bary_coord[i] = {apply_eqn(eqns[0], p[i]) * area_inverse,
                           apply_eqn(eqns[1], p[i]) * area_inverse,
                           apply_eqn(eqns[2], p[i]) * area_inverse};
        }
        /* Launch fs */
        /* Setup GfxFSInfo */
        GfxFSInfo fs_info = {
            .gfx_state_addr = gfxtate_addr_,
            .stack_base = fs_stack_base_,
            .bin_id = static_cast<uint32_t>(bin_id),
            .quad_id = static_cast<uint32_t>(y * 640 / 2 + x),
            .pix_mask = {p_result[0], p_result[1], p_result[2], p_result[3]},
            .vert_idx = {static_cast<uint32_t>(prim_idx[0]),
                         static_cast<uint32_t>(prim_idx[1]),
                         static_cast<uint32_t>(prim_idx[2])},
            /* clang-format off */
            .bary_coord = {
              {
                  bary_coord[0][0],
                  bary_coord[0][1],
                  bary_coord[0][2],
              },
              {
                  bary_coord[1][0],
                  bary_coord[1][1],
                  bary_coord[1][2],
              },
              {
                  bary_coord[2][0],
                  bary_coord[2][1],
                  bary_coord[2][2],
              },
              {
                  bary_coord[3][0],
                  bary_coord[3][1],
                  bary_coord[3][2],
              },
            },
            /* clang-format on */
        };
        for (size_t s = 0; s < sizeof(fs_info); s++) {
          mem_if_->sb(info_addr + s, reinterpret_cast<uint8_t *>(&fs_info)[s]);
        }

        /* Launch FS. Time only the shader dispatch so the caller can derive the
           fixed-function raster time by subtracting it from the total. */
        auto fs_t0 = std::chrono::high_resolution_clock::now();
        if (fragment_launcher_) {
          fragment_launcher_(fs_entry, info_addr);
        } else {
          usc_->launch_workgroup(fs_entry, info_addr, 4);
        }
        auto fs_t1 = std::chrono::high_resolution_clock::now();
        shader_ns_ +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(fs_t1 - fs_t0)
                .count();
      }
    }
  }
  return;
}

}  // namespace gfx
