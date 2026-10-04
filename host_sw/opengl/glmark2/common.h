#pragma once

#include <glad/gles2.h>

#include <glm/glm.hpp>
#include <vector>

extern const int glmark2_width;
extern const int glmark2_height;

struct Mesh {
  GLuint vao = 0;
  std::vector<GLuint> vbos;
  GLsizei vertex_count = 0;
};

Mesh make_mesh(const std::vector<std::vector<float>> &attributes,
               const std::vector<GLint> &sizes);
void destroy_mesh(Mesh &mesh);
void draw_mesh(const Mesh &mesh);
glm::mat4 projection_matrix(float near_plane, float far_plane);
