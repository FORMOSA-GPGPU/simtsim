#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
typedef struct {
  float t;
  float3 normal;
} BoxHit;

static float intersect_sphere(float3 ro, float3 rd, float3 center, float radius) {
  float3 oc = ro - center;
  float b = dot(oc, rd);
  float c = dot(oc, oc) - radius * radius;
  float h = b * b - c;
  if (h < 0.0f) return -1.0f;
  float sqrt_h = sqrt(h);
  float t = -b - sqrt_h;
  if (t < 0.0f) t = -b + sqrt_h;
  return t;
}

static BoxHit intersect_box(float3 ro, float3 rd, float3 box_min, float3 box_max) {
  BoxHit res;
  res.t = -1.0f;
  res.normal = (float3)(0.0f, 0.0f, 0.0f);

  float tmin = -100000.0f;
  float tmax =  100000.0f;

  if (fabs(rd.x) > 0.0001f) {
    float tx1 = (box_min.x - ro.x) / rd.x;
    float tx2 = (box_max.x - ro.x) / rd.x;
    tmin = fmax(tmin, fmin(tx1, tx2));
    tmax = fmin(tmax, fmax(tx1, tx2));
  } else if (ro.x < box_min.x || ro.x > box_max.x) {
    return res;
  }

  if (fabs(rd.y) > 0.0001f) {
    float ty1 = (box_min.y - ro.y) / rd.y;
    float ty2 = (box_max.y - ro.y) / rd.y;
    tmin = fmax(tmin, fmin(ty1, ty2));
    tmax = fmin(tmax, fmax(ty1, ty2));
  } else if (ro.y < box_min.y || ro.y > box_max.y) {
    return res;
  }

  if (fabs(rd.z) > 0.0001f) {
    float tz1 = (box_min.z - ro.z) / rd.z;
    float tz2 = (box_max.z - ro.z) / rd.z;
    tmin = fmax(tmin, fmin(tz1, tz2));
    tmax = fmin(tmax, fmax(tz1, tz2));
  } else if (ro.z < box_min.z || ro.z > box_max.z) {
    return res;
  }

  if (tmax < tmin || tmax < 0.0f) return res;

  float3 hit = ro + rd * tmin;
  float eps = 0.001f;

  if      (fabs(hit.x - box_min.x) < eps) res.normal = (float3)(-1, 0, 0);
  else if (fabs(hit.x - box_max.x) < eps) res.normal = (float3)( 1, 0, 0);
  else if (fabs(hit.y - box_min.y) < eps) res.normal = (float3)(0, -1, 0);
  else if (fabs(hit.y - box_max.y) < eps) res.normal = (float3)(0,  1, 0);
  else if (fabs(hit.z - box_min.z) < eps) res.normal = (float3)(0, 0, -1);
  else                                     res.normal = (float3)(0, 0,  1);

  res.t = tmin;
  return res;
}

__kernel void raytracer(__global uchar *img, int width, int height) {
  int px = get_global_id(0);
  int py = get_global_id(1);

  if (px >= width || py >= height) return;

  float u = (px / (float)width)  * 2.0f - 1.0f;
  float v = (py / (float)height) * 2.0f - 1.0f;
  u *= (float)width / (float)height;

  float3 ro        = (float3)(0.0f, -1.0f, -3.0f);
  float3 rd        = normalize((float3)(u, v, 1.5f));
  float3 light_dir = normalize((float3)(0.5f, -1.0f, -0.5f));

  float3 sph_center = (float3)(-1.1f, 0.0f, 1.0f);
  float  sph_rad    = 1.0f;
  float3 box_min    = (float3)(0.5f, -0.5f, 0.2f);
  float3 box_max    = (float3)(1.5f,  0.5f, 1.2f);

  float  t_final = 10000.0f;
  float3 color   = (float3)(0.1f, 0.1f, 0.1f);

  /* Trace sphere */
  float t_sph = intersect_sphere(ro, rd, sph_center, sph_rad);
  if (t_sph > 0.0f && t_sph < t_final) {
    t_final = t_sph;
    float3 hit  = ro + rd * t_sph;
    float3 norm = normalize(hit - sph_center);
    float diff  = fmax(dot(norm, light_dir), 0.0f);
    color = (float3)(1.0f, 0.2f, 0.2f) * (diff + 0.1f);
  }

  /* Trace box */
  BoxHit box_hit = intersect_box(ro, rd, box_min, box_max);
  if (box_hit.t > 0.0f && box_hit.t < t_final) {
    float diff = fmax(dot(box_hit.normal, light_dir), 0.0f);
    color = (float3)(0.2f, 0.8f, 0.2f) * (diff + 0.1f);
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

    cl::Kernel kernel(program, "raytracer");

    size_t total_bytes = (size_t)width * height * 3;
    cl::Buffer buf_img(ctx, CL_MEM_WRITE_ONLY, total_bytes);

    kernel.setArg(0, buf_img);
    kernel.setArg(1, width);
    kernel.setArg(2, height);

    founding::log(
        founding::LogColor::Yellow,
        fmt::format("Launching raytracer ({}x{}, RGB)", width, height));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(width, height), cl::NDRange(16, 16));

    auto buf_out = std::make_unique<uint8_t[]>(total_bytes);
    queue.enqueueReadBuffer(buf_img, CL_TRUE, 0, total_bytes, buf_out.get());

    founding::write_png("raytrace.png", width, height, 3, buf_out.get());
    founding::log(founding::LogColor::Green, "Pass");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
