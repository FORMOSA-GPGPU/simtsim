#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void mandelbrot(__global uchar *img, int width, int height,
                         int max_iter) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  double real_min = -2.0;
  double real_max =  1.0;
  double imag_min = -1.0;
  double imag_max =  1.0;

  double cr = real_min + (x / (double)width)  * (real_max - real_min);
  double ci = imag_min + (y / (double)height) * (imag_max - imag_min);

  double zr = 0.0;
  double zi = 0.0;
  int iter = 0;

  while (iter < max_iter) {
    double zr2 = zr * zr;
    double zi2 = zi * zi;
    if (zr2 + zi2 > 4.0) break;
    zi = 2.0 * zr * zi + ci;
    zr = zr2 - zi2 + cr;
    iter++;
  }

  img[y * width + x] = (uchar)iter;
}
)ocl";

int main() {
  int width = 640;
  int height = 480;
  int max_iter = 100;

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

    cl::Kernel kernel(program, "mandelbrot");

    size_t num_pixels = (size_t)width * height;
    cl::Buffer buf_img(ctx, CL_MEM_WRITE_ONLY, num_pixels);

    kernel.setArg(0, buf_img);
    kernel.setArg(1, width);
    kernel.setArg(2, height);
    kernel.setArg(3, max_iter);

    founding::log(founding::LogColor::Yellow,
                  fmt::format("Launching mandelbrot ({}x{}, iter={})", width,
                              height, max_iter));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(width, height), cl::NDRange(8, 8));

    auto buf_out = std::make_unique<uint8_t[]>(num_pixels);
    queue.enqueueReadBuffer(buf_img, CL_TRUE, 0, num_pixels, buf_out.get());

    /* Verify against CPU reference */
    founding::log(founding::LogColor::Yellow, "Host calculation");
    constexpr double REAL_MIN = -2.0;
    constexpr double REAL_MAX = 1.0;
    constexpr double IMAG_MIN = -1.0;
    constexpr double IMAG_MAX = 1.0;

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        double cr = REAL_MIN + (x / (double)width) * (REAL_MAX - REAL_MIN);
        double ci = IMAG_MIN + (y / (double)height) * (IMAG_MAX - IMAG_MIN);

        double zr = 0.0;
        double zi = 0.0;
        int iter = 0;

        while (iter < max_iter) {
          double zr2 = zr * zr;
          double zi2 = zi * zi;
          if (zr2 + zi2 > 4.0) break;
          zi = 2.0 * zr * zi + ci;
          zr = zr2 - zi2 + cr;
          iter++;
        }

        uint8_t expected = (uint8_t)iter;
        uint8_t actual = buf_out[y * width + x];

        if (actual != expected) {
          founding::log(
              founding::LogColor::Red,
              fmt::format("Mismatch at [{},{}]: cr={}, ci={}, expected={}, "
                          "got={}",
                          x, y, cr, ci, (int)expected, (int)actual));
          return 1;
        }
      }
    }

    founding::write_png("mandelbrot.png", width, height, 1, buf_out.get());
    founding::log(founding::LogColor::Green, "Pass");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
