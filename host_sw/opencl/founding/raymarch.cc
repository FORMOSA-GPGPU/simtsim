#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
static float mix_f(float x, float y, float a) {
  return x * (1.0f - a) + y * a;
}

static float sd_sphere(float3 p, float r) {
  return length(p) - r;
}

static float smin(float a, float b, float k) {
  float h = clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return mix_f(b, a, h) - k * h * (1.0f - h);
}

static float map_scene(float3 p) {
  float d1 = sd_sphere(p - (float3)( 0.0f,  0.0f, 0.0f), 1.0f);
  float d2 = sd_sphere(p - (float3)( 1.2f,  0.4f, 0.0f), 0.7f);
  float d3 = sd_sphere(p - (float3)(-0.8f,  0.9f, 0.2f), 0.6f);
  float d4 = sd_sphere(p - (float3)( 1.2f, -0.4f, 0.0f), 0.6f);
  float smooth_k = 0.4f;
  float scene = smin(d1, d2, smooth_k);
  scene = smin(scene, d3, smooth_k);
  scene = smin(scene, d4, smooth_k);
  return scene;
}

static float3 calc_normal(float3 p) {
  float eps = 0.001f;
  float center = map_scene(p);
  float3 n = (float3)(
    map_scene((float3)(p.x + eps, p.y, p.z)) - center,
    map_scene((float3)(p.x, p.y + eps, p.z)) - center,
    map_scene((float3)(p.x, p.y, p.z + eps)) - center
  );
  return normalize(n);
}

static float raymarch_dist(float3 ro, float3 rd) {
  float t = 0.0f;
  for (int i = 0; i < 64; i++) {
    float3 p = ro + rd * t;
    float d = map_scene(p);
    if (d < 0.001f) return t;
    if (t > 20.0f) break;
    t += d;
  }
  return -1.0f;
}

__kernel void metaballs(__global uchar *img, int width, int height) {
  int px = get_global_id(0);
  int py = get_global_id(1);

  if (px >= width || py >= height) return;

  float u = (px / (float)width)  * 2.0f - 1.0f;
  float v = (py / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;

  float3 ro = (float3)(0.0f, 0.5f, -3.5f);
  float3 rd = normalize((float3)(u, v, 1.5f));
  float3 light_dir = normalize((float3)(0.5f, -1.0f, -0.5f));

  float t = raymarch_dist(ro, rd);

  float3 color = (float3)(0.05f, 0.05f, 0.1f);

  if (t > 0.0f) {
    float3 p    = ro + rd * t;
    float3 norm = calc_normal(p);

    float diff = fmax(dot(norm, light_dir), 0.0f);

    float3 view_dir = rd * -1.0f;
    float3 half_dir = normalize(light_dir + view_dir);
    float spec_angle = fmax(dot(norm, half_dir), 0.0f);
    float spec = spec_angle;
    spec = spec * spec;
    spec = spec * spec;
    spec = spec * spec;
    spec = spec * spec;

    float3 obj_col      = (float3)(0.9f, 0.6f, 0.2f);
    float3 diffuse_part = obj_col * diff;
    float3 spec_part    = (float3)(1.0f, 1.0f, 1.0f) * (spec * 0.8f);
    float3 ambient      = obj_col * 0.1f;

    color = diffuse_part + spec_part + ambient;
  }

  int idx = (py * width + px) * 3;
  img[idx + 0] = (uchar)(clamp(color.x, 0.0f, 1.0f) * 255.0f);
  img[idx + 1] = (uchar)(clamp(color.y, 0.0f, 1.0f) * 255.0f);
  img[idx + 2] = (uchar)(clamp(color.z, 0.0f, 1.0f) * 255.0f);
}
)ocl";

int main() {
  int width = 1024;
  int height = 1024;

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

    cl::Kernel kernel(program, "metaballs");

    size_t total_bytes = (size_t)width * height * 3;
    cl::Buffer buf_img(ctx, CL_MEM_WRITE_ONLY, total_bytes);

    kernel.setArg(0, buf_img);
    kernel.setArg(1, width);
    kernel.setArg(2, height);

    founding::log(
        founding::LogColor::Yellow,
        fmt::format("Launching raymarch ({}x{}, RGB)", width, height));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(width, height), cl::NDRange(16, 16));

    auto buf_out = std::make_unique<uint8_t[]>(total_bytes);
    queue.enqueueReadBuffer(buf_img, CL_TRUE, 0, total_bytes, buf_out.get());

    founding::write_png("raymarch.png", width, height, 3, buf_out.get());
    founding::log(founding::LogColor::Green, "Pass");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
