#include "util.h"

#include <fmt/core.h>

#include <cstdint>
#include <string>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace founding {

std::string runfile(const std::string &path) {
  return std::string(SIMTSIM_ROOT) + "build/" + path;
}

void log(LogColor color, std::string msg) {
  constexpr const char *codes[] = {
      "\033[0m",  "\033[31m", "\033[32m", "\033[33m",
      "\033[34m", "\033[35m", "\033[36m",
  };
  const char *code = codes[static_cast<int>(color)];
  const char *reset = color == LogColor::Default ? "" : "\033[0m";
  fmt::print("{}{}{}\n", code, msg, reset);
}

void STBImageDeleter::operator()(uint8_t *ptr) const {
  if (ptr) {
    stbi_image_free(ptr);
  }
}

int write_png(const std::string &path, int width, int height, int channels,
              const uint8_t *data) {
  return stbi_write_png(path.c_str(), width, height, channels, data,
                        width * channels);
}

STBImagePtr read_png(const std::string &path, int *width, int *height,
                     int *channels, int desired_channels) {
  uint8_t *data =
      stbi_load(path.c_str(), width, height, channels, desired_channels);
  return STBImagePtr{data};
}

bool rgb_diff(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1, uint8_t g1,
              uint8_t b1) {
  return r0 != r1 || g0 != g1 || b0 != b1;
}

} /* namespace founding */
