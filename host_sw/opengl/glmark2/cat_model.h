#pragma once

#include <glm/glm.hpp>
#include <string>
#include <vector>

struct CatModel {
  std::vector<float> positions;
  std::vector<float> normals;
  glm::vec3 min_position;
  glm::vec3 max_position;
};

CatModel load_cat_model(const std::string &path);
