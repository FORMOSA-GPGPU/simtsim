#pragma once

#include <glm/glm.hpp>
#include <string>
#include <vector>

struct CubeModel {
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<float> texcoords;
  glm::vec3 min_position;
  glm::vec3 max_position;
};

CubeModel load_cube_model(const std::string &path);
