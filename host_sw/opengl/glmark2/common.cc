#include "common.h"

#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>

const int glmark2_width = 640;
const int glmark2_height = 480;

Mesh make_mesh(const std::vector<std::vector<float>> &attributes,
               const std::vector<GLint> &sizes) {
  if (attributes.empty() || attributes.size() != sizes.size()) {
    throw std::runtime_error("Invalid mesh attributes");
  }

  Mesh mesh;
  mesh.vertex_count = static_cast<GLsizei>(attributes[0].size() / sizes[0]);
  glGenVertexArrays(1, &mesh.vao);
  glBindVertexArray(mesh.vao);
  mesh.vbos.resize(attributes.size());
  glGenBuffers(static_cast<GLsizei>(mesh.vbos.size()), mesh.vbos.data());

  for (size_t i = 0; i < attributes.size(); ++i) {
    if (attributes[i].size() !=
        static_cast<size_t>(mesh.vertex_count * sizes[i])) {
      throw std::runtime_error("Mismatched mesh attribute length");
    }
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbos[i]);
    glBufferData(GL_ARRAY_BUFFER, attributes[i].size() * sizeof(float),
                 attributes[i].data(), GL_STATIC_DRAW);
    glVertexAttribPointer(static_cast<GLuint>(i), sizes[i], GL_FLOAT, GL_FALSE,
                          sizes[i] * sizeof(float), nullptr);
    glEnableVertexAttribArray(static_cast<GLuint>(i));
  }

  glBindVertexArray(0);
  return mesh;
}

void destroy_mesh(Mesh &mesh) {
  glDeleteBuffers(static_cast<GLsizei>(mesh.vbos.size()), mesh.vbos.data());
  glDeleteVertexArrays(1, &mesh.vao);
}

void draw_mesh(const Mesh &mesh) {
  glBindVertexArray(mesh.vao);
  glDrawArrays(GL_TRIANGLES, 0, mesh.vertex_count);
  glBindVertexArray(0);
}

glm::mat4 projection_matrix(float near_plane, float far_plane) {
  return glm::perspective(glm::radians(60.0f),
                          static_cast<float>(glmark2_width) / glmark2_height,
                          near_plane, far_plane);
}
