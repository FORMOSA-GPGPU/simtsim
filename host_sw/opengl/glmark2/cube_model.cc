#include "cube_model.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

static uint16_t read_u16(std::ifstream &input) {
  uint8_t data[2];
  input.read(reinterpret_cast<char *>(data), sizeof(data));
  if (!input) {
    throw std::runtime_error("Unexpected end of cube model");
  }
  return static_cast<uint16_t>(data[0]) | static_cast<uint16_t>(data[1]) << 8;
}

static uint32_t read_u32(std::ifstream &input) {
  uint8_t data[4];
  input.read(reinterpret_cast<char *>(data), sizeof(data));
  if (!input) {
    throw std::runtime_error("Unexpected end of cube model");
  }
  return static_cast<uint32_t>(data[0]) | static_cast<uint32_t>(data[1]) << 8 |
         static_cast<uint32_t>(data[2]) << 16 |
         static_cast<uint32_t>(data[3]) << 24;
}

static float read_float(std::ifstream &input) {
  uint32_t bits = read_u32(input);
  float value;
  static_assert(sizeof(value) == sizeof(bits));
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

static void skip_string(std::ifstream &input) {
  char value;
  do {
    input.get(value);
    if (!input) {
      throw std::runtime_error("Invalid cube model object name");
    }
  } while (value != '\0');
}

CubeModel load_cube_model(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Unable to open cube model: " + path);
  }

  std::vector<glm::vec3> source_positions;
  std::vector<glm::vec2> source_texcoords;
  std::vector<glm::uvec3> faces;
  while (input.peek() != std::ifstream::traits_type::eof()) {
    uint16_t chunk_id = read_u16(input);
    uint32_t chunk_length = read_u32(input);
    if (chunk_length < 6) {
      throw std::runtime_error("Invalid cube model chunk");
    }

    if (chunk_id == 0x4d4d || chunk_id == 0x3d3d || chunk_id == 0x4100) {
      continue;
    }
    if (chunk_id == 0x4000) {
      skip_string(input);
      continue;
    }
    if (chunk_id == 0x4110) {
      uint16_t count = read_u16(input);
      source_positions.resize(count);
      for (glm::vec3 &position : source_positions) {
        position.x = read_float(input);
        position.y = read_float(input);
        position.z = read_float(input);
      }
      continue;
    }
    if (chunk_id == 0x4120) {
      uint16_t count = read_u16(input);
      faces.resize(count);
      for (glm::uvec3 &face : faces) {
        face.x = read_u16(input);
        face.y = read_u16(input);
        face.z = read_u16(input);
        read_u16(input);
      }
      continue;
    }
    if (chunk_id == 0x4140) {
      uint16_t count = read_u16(input);
      source_texcoords.resize(count);
      for (glm::vec2 &texcoord : source_texcoords) {
        texcoord.x = read_float(input);
        texcoord.y = read_float(input);
      }
      continue;
    }

    input.seekg(chunk_length - 6, std::ios::cur);
    if (!input) {
      throw std::runtime_error("Invalid cube model chunk length");
    }
  }

  if (source_positions.empty() || faces.empty() ||
      source_texcoords.size() != source_positions.size()) {
    throw std::runtime_error("Cube model has incomplete geometry");
  }

  std::vector<glm::vec3> source_normals(source_positions.size(),
                                        glm::vec3(0.0f));
  for (const glm::uvec3 &face : faces) {
    if (face.x >= source_positions.size() ||
        face.y >= source_positions.size() ||
        face.z >= source_positions.size()) {
      throw std::runtime_error("Cube model face index is out of range");
    }
    glm::vec3 normal = glm::normalize(
        glm::cross(source_positions[face.y] - source_positions[face.x],
                   source_positions[face.z] - source_positions[face.x]));
    source_normals[face.x] += normal;
    source_normals[face.y] += normal;
    source_normals[face.z] += normal;
  }
  for (glm::vec3 &normal : source_normals) {
    normal = glm::normalize(normal);
  }

  CubeModel model;
  float maximum = std::numeric_limits<float>::max();
  model.min_position = glm::vec3(maximum);
  model.max_position = glm::vec3(-maximum);
  model.positions.reserve(faces.size() * 9);
  model.normals.reserve(faces.size() * 9);
  model.texcoords.reserve(faces.size() * 6);
  for (const glm::vec3 &position : source_positions) {
    model.min_position = glm::min(model.min_position, position);
    model.max_position = glm::max(model.max_position, position);
  }
  for (const glm::uvec3 &face : faces) {
    for (unsigned int index : {face.x, face.y, face.z}) {
      const glm::vec3 &position = source_positions[index];
      const glm::vec3 &normal = source_normals[index];
      const glm::vec2 &texcoord = source_texcoords[index];
      model.positions.insert(model.positions.end(),
                             {position.x, position.y, position.z});
      model.normals.insert(model.normals.end(), {normal.x, normal.y, normal.z});
      model.texcoords.insert(model.texcoords.end(), {texcoord.x, texcoord.y});
    }
  }
  return model;
}
