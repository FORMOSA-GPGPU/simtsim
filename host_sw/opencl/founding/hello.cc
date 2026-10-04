#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <vector>

#include "common/util.h"

int main() {
  try {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);

    founding::log(founding::LogColor::Default,
                  fmt::format("Platforms found: {}", platforms.size()));
    if (platforms.empty()) {
      founding::log(founding::LogColor::Red, "No OpenCL platforms available");
      return 1;
    }

    cl::Platform platform = platforms[0];
    founding::log(
        founding::LogColor::Default,
        fmt::format("Platform: {}", platform.getInfo<CL_PLATFORM_NAME>()));

    std::vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);

    founding::log(founding::LogColor::Default,
                  fmt::format("Devices found: {}", devices.size()));
    if (devices.empty()) {
      founding::log(founding::LogColor::Red, "No OpenCL devices available");
      return 1;
    }

    cl::Device device = devices[0];
    founding::log(
        founding::LogColor::Default,
        fmt::format("Device name:     {}", device.getInfo<CL_DEVICE_NAME>()));
    founding::log(
        founding::LogColor::Default,
        fmt::format("Device vendor:   {}", device.getInfo<CL_DEVICE_VENDOR>()));
    founding::log(founding::LogColor::Default,
                  fmt::format("Device version:  {}",
                              device.getInfo<CL_DEVICE_VERSION>()));
    founding::log(founding::LogColor::Default,
                  fmt::format("Compute units:   {}",
                              device.getInfo<CL_DEVICE_MAX_COMPUTE_UNITS>()));
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }

  return 0;
}
