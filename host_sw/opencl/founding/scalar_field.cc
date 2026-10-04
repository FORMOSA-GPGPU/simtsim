#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
typedef struct {
  float x, y, radius;
} PointCharge;

__kernel void scalar_field(__global uchar *img, int width, int height) {
  int px = get_global_id(0);
  int py = get_global_id(1);

  if (px >= width || py >= height) return;

  float u = (px / (float)width)  * 2.0f - 1.0f;
  float v = (py / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;

  PointCharge charges[5];
  charges[0].x =  0.0f; charges[0].y =  0.0f; charges[0].radius = 0.4f;
  charges[1].x =  0.6f; charges[1].y =  0.4f; charges[1].radius = 0.3f;
  charges[2].x = -0.6f; charges[2].y = -0.4f; charges[2].radius = 0.3f;
  charges[3].x = -0.5f; charges[3].y =  0.5f; charges[3].radius = 0.2f;
  charges[4].x =  0.4f; charges[4].y = -0.6f; charges[4].radius = 0.2f;

  float potential = 0.0f;
  for (int i = 0; i < 5; i++) {
    float dx = u - charges[i].x;
    float dy = v - charges[i].y;
    float dist = sqrt(dx * dx + dy * dy);
    dist = fmax(dist, 0.001f);
    potential += charges[i].radius / dist;
  }

  float3 color = (float3)(0.0f, 0.0f, 0.0f);

  if (potential > 2.5f) {
    color = (float3)(1.0f, 1.0f, 1.0f);
  } else if (potential > 1.0f) {
    float t = (potential - 1.0f) / 1.5f;
    color = (float3)(1.0f, t, 0.0f);
  } else if (potential > 0.5f) {
    float t = (potential - 0.5f) / 0.5f;
    color = (float3)(t, 0.0f, 1.0f - t);
  } else {
    float t = potential / 0.5f;
    color = (float3)(0.0f, 0.0f, t * 0.5f);
  }

  float rings = potential * 10.0f;
  int ring_id = (int)rings;
  float frac = rings - (float)ring_id;
  if (frac < 0.1f) {
    color = (float3)(0.0f, 0.0f, 0.0f);
  }

  int idx = (py * width + px) * 3;
  img[idx + 0] = (uchar)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
  img[idx + 1] = (uchar)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
  img[idx + 2] = (uchar)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
}
)ocl";

int main() {
  int width = 640;
  int height = 480;

  try {
    /* Find platform and device */
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    cl::Platform platform = platforms[0];

    std::vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
    cl::Device device = devices[0];

    /* Create context and command queue */
    cl::Context ctx(device);
    cl::CommandQueue queue(ctx, device);

    /* Build program */
    cl::Program program(ctx, kernel_src);
    try {
      program.build({device});
    } catch (cl::Error &) {
      founding::log(
          founding::LogColor::Red,
          fmt::format("Build error:\n{}",
                      program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device)));
      return 1;
    }

    cl::Kernel kernel(program, "scalar_field");

    size_t total_bytes = (size_t)width * height * 3;
    cl::Buffer buf_img(ctx, CL_MEM_WRITE_ONLY, total_bytes);

    kernel.setArg(0, buf_img);
    kernel.setArg(1, width);
    kernel.setArg(2, height);

    founding::log(
        founding::LogColor::Yellow,
        fmt::format("Launching scalar field ({}x{}, RGB)", width, height));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(width, height), cl::NDRange(8, 8));

    auto buf_out = std::make_unique<uint8_t[]>(total_bytes);
    queue.enqueueReadBuffer(buf_img, CL_TRUE, 0, total_bytes, buf_out.get());

    founding::write_png("scalar_field.png", width, height, 3, buf_out.get());
    founding::log(founding::LogColor::Red,
                  "No verification, inspect output image");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
