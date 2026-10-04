#pragma once

#include <fmt/core.h>
#include <stb_image.h>

#include <cstdint>
#include <memory>
#include <string>

#include "sim_device.h"

namespace test {

enum class LogColor { Default, Red, Green, Yellow, Blue, Magenta, Cyan };

SimDeviceConfig parse_config(int argc, char **argv);

std::string runfile(const std::string &path);

void log(LogColor color, std::string msg);

struct STBImageDeleter {
  void operator()(uint8_t *ptr) const;
};

using STBImagePtr = std::unique_ptr<uint8_t[], STBImageDeleter>;

int write_png(const std::string &path, int width, int height, int channels,
              const uint8_t *data);

STBImagePtr read_png(const std::string &path, int *width, int *height,
                     int *channels, int desired_channels);

bool rgb_diff(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1, uint8_t g1,
              uint8_t b1);

}  // namespace test
