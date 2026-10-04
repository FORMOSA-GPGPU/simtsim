#include "util.h"

#include <fmt/core.h>

#include <cstdint>
#include <string>
#include <string_view>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "sim_device.h"

namespace test {

SimDeviceConfig parse_config(int argc, char **argv) {
  SimDeviceConfig config;
  for (int i = 0; i < argc; i++) {
    std::string_view arg(argv[i]);
    if (arg == "debug") {
      config.debug = true;
    } else if (arg == "mt") {
      config.mt = true;
    } else if (arg == "mt2") {
      config.mt2 = true;
    } else if (arg == "simd") {
      config.simd = true;
    } else if (arg == "ct") {
      config.ct = true;
    } else if (arg == "aot") {
      config.aot = true;
    } else if (arg == "cuda") {
      config.cuda = true;
    } else if (arg == "cuda_vs") {
      config.cuda_vs = true;
    } else if (arg == "cuda_vsfs") {
      config.cuda_vsfs = true;
    } else if (arg == "cuda_full") {
      config.cuda_full = true;
    } else if (arg == "binblk") {
      config.binblk = true;
    } else if (arg == "bench") {
      config.bench = true;
    } else if (arg == "sremap") {
      config.sremap = true;
    } else if (arg.substr(0, 7) == "thread=") {
      config.num_threads = std::stoi(std::string(arg.substr(7)));
    } else if (arg.substr(0, 7) == "maxreg=") {
      config.maxreg = std::stoi(std::string(arg.substr(7)));
    } else if (arg.substr(0, 4) == "ptx=") {
      config.ptx_file = std::string(arg.substr(4));
    }
  }
  return config;
}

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

}  // namespace test
