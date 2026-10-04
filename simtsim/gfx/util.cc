#include "util.h"

#include <algorithm>
#include <cstdlib>

#include "fmt/core.h"
#include "warp_size.h"

namespace gfx {

/* The gfx pipeline assumes one fragment quad per warp and is warp=4 only */
void check_warp_size() {
#if NUM_THREADS != 4
  fmt::print(stderr, "gfx path requires SIMTSIM_WARP_SIZE=4 (built with {})\n",
             NUM_THREADS);
  abort();
#endif
}

uint64_t reverse_bits_in_byte(uint64_t n) {
  n = ((n & 0x5555555555555555) << 1) | ((n & 0xAAAAAAAAAAAAAAAA) >> 1);
  n = ((n & 0x3333333333333333) << 2) | ((n & 0xCCCCCCCCCCCCCCCC) >> 2);
  n = ((n & 0x0F0F0F0F0F0F0F0F) << 4) | ((n & 0xF0F0F0F0F0F0F0F0) >> 4);
  return n;
}

glm::vec3 calc_eqn_var(const glm::vec2 &a, const glm::vec2 &b) {
  auto var0 = b[1] - a[1];
  auto var1 = a[0] - b[0];
  /* Evaluate the cross term in double precision. The product of two floats is
   * exact in double, so var2 is the correctly rounded value of the true
   * determinant and is exactly antisymmetric under swapping the endpoints:
   * calc_eqn_var(a, b) is the exact negation of calc_eqn_var(b, a). A single-
   * precision "b.x*a.y - a.x*b.y" instead gets contracted into a fused
   * multiply-add that keeps one product at full precision and rounds the other.
   * The two triangles sharing an edge pass its endpoints in opposite order, so
   * that asymmetric rounding makes their shared edge functions disagree by a
   * fraction of a unit. A pixel centered on the edge can then land just outside
   * both triangles, leaving a one-pixel crack that exposes whatever was drawn
   * behind them. */
  float var2 = static_cast<float>(static_cast<double>(b[0]) * a[1] -
                                  static_cast<double>(a[0]) * b[1]);
  return glm::vec3{var0, var1, var2};
}

float calc_triangle_signed_area(const std::array<glm::vec3, 3> &eqns) {
  return eqns[0][2] + eqns[1][2] + eqns[2][2];
}

bool cull_triangle(const std::array<glm::vec3, 3> &eqns, GfxCullFace cull_face,
                   bool front_ccw) {
  float signed_area = calc_triangle_signed_area(eqns);
  if (signed_area == 0.0f) {
    return true;
  }

  bool counter_clockwise = signed_area > 0.0f;
  GfxCullFace face =
      counter_clockwise == front_ccw ? GfxCullFace::FRONT : GfxCullFace::BACK;
  return (static_cast<uint32_t>(face) & static_cast<uint32_t>(cull_face)) != 0;
}

void normalize_triangle_eqns(std::array<glm::vec3, 3> &eqns) {
  float signed_area = calc_triangle_signed_area(eqns);
  if (signed_area < 0.0f) {
    for (glm::vec3 &eqn : eqns) {
      eqn = -eqn;
    }
  }
}

bool p_in_t(const glm::vec3 &eqn, const glm::vec2 &p) {
  return eqn[0] * p[0] + eqn[1] * p[1] + eqn[2] >= 0;
}

std::array<glm::ivec2, 2> calc_aabb(const int tile_size,
                                    const std::array<glm::vec2, 3> &t,
                                    const int xres, const int yres) {
  auto max_x =
      static_cast<int>(std::max(t[0].x, std::max(t[1].x, t[2].x)) / tile_size);
  auto max_y =
      static_cast<int>(std::max(t[0].y, std::max(t[1].y, t[2].y)) / tile_size);
  auto min_x =
      static_cast<int>(std::min(t[0].x, std::min(t[1].x, t[2].x)) / tile_size);
  auto min_y =
      static_cast<int>(std::min(t[0].y, std::min(t[1].y, t[2].y)) / tile_size);
  max_x = std::min(max_x, xres / tile_size - 1);
  max_y = std::min(max_y, yres / tile_size - 1);
  min_x = std::max(min_x, 0);
  min_y = std::max(min_y, 0);
  return std::array<glm::ivec2, 2>{glm::ivec2{min_x, min_y},
                                   glm::ivec2{max_x, max_y}};
}

float apply_eqn(const glm::vec3 &eqn, const glm::vec2 &p) {
  return eqn[0] * p[0] + eqn[1] * p[1] + eqn[2];
}

}  // namespace gfx
