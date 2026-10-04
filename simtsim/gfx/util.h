#pragma once

#include <array>
#include <glm/glm.hpp>

#include "gfx/types.h"

namespace gfx {

glm::vec3 calc_eqn_var(const glm::vec2 &a, const glm::vec2 &b);
float calc_triangle_signed_area(const std::array<glm::vec3, 3> &eqns);
bool cull_triangle(const std::array<glm::vec3, 3> &eqns, GfxCullFace cull_face,
                   bool front_ccw);
void normalize_triangle_eqns(std::array<glm::vec3, 3> &eqns);
bool p_in_t(const glm::vec3 &eqn, const glm::vec2 &p);
std::array<glm::ivec2, 2> calc_aabb(const int tile_size,
                                    const std::array<glm::vec2, 3> &t,
                                    const int xres, const int yres);
float apply_eqn(const glm::vec3 &eqn, const glm::vec2 &p);

uint64_t reverse_bits_in_byte(uint64_t n);

void check_warp_size();

}  // namespace gfx
