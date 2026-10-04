#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void blur(__global uchar *out, __global const uchar *in,
                   int width, int height) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  int sum_r = 0, sum_g = 0, sum_b = 0, count = 0;

  for (int r = -1; r <= 1; r++) {
    for (int c = -1; c <= 1; c++) {
      int cur_row = y + r;
      int cur_col = x + c;
      if (cur_row >= 0 && cur_row < height && cur_col >= 0 && cur_col < width) {
        int idx = (cur_row * width + cur_col) * 3;
        sum_r += in[idx];
        sum_g += in[idx + 1];
        sum_b += in[idx + 2];
        count++;
      }
    }
  }

  int out_idx = (y * width + x) * 3;
  out[out_idx]     = sum_r / count;
  out[out_idx + 1] = sum_g / count;
  out[out_idx + 2] = sum_b / count;
}
)ocl";

int main() {
  int width = 640;
  int height = 480;
  int channels = 3;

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

    cl::Kernel kernel(program, "blur");

    /* Load input image */
    int img_w, img_h, img_ch;
    auto buf_in =
        founding::read_png(founding::runfile("test/asset/blur_640x480.jpg"),
                           &img_w, &img_h, &img_ch, 3);
    if (!buf_in) {
      founding::log(founding::LogColor::Red, "Error loading image");
      return 1;
    }

    size_t buf_size = (size_t)width * height * channels;

    /* Create buffers */
    cl::Buffer buf_in_cl(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, buf_size,
                         buf_in.get());
    cl::Buffer buf_out_cl(ctx, CL_MEM_WRITE_ONLY, buf_size);

    kernel.setArg(0, buf_out_cl);
    kernel.setArg(1, buf_in_cl);
    kernel.setArg(2, width);
    kernel.setArg(3, height);

    founding::log(founding::LogColor::Yellow, "Launching kernel");

    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(width, height), cl::NDRange(8, 8));

    /* Read result */
    auto buf_out = std::make_unique<uint8_t[]>(buf_size);
    queue.enqueueReadBuffer(buf_out_cl, CL_TRUE, 0, buf_size, buf_out.get());

    founding::write_png("blur.png", width, height, channels, buf_out.get());

    /* Verify against CPU reference */
    founding::log(founding::LogColor::Yellow, "Start verification");
    for (int row = 0; row < height; row++) {
      for (int col = 0; col < width; col++) {
        int sum_r = 0, sum_g = 0, sum_b = 0, count = 0;

        /* 3x3 window loop */
        for (int r = -1; r <= 1; r++) {
          for (int c = -1; c <= 1; c++) {
            int cur_row = row + r;
            int cur_col = col + c;
            if (cur_row >= 0 && cur_row < height && cur_col >= 0 &&
                cur_col < width) {
              int idx = (cur_row * width + cur_col) * channels;
              sum_r += buf_in[idx + 0];
              sum_g += buf_in[idx + 1];
              sum_b += buf_in[idx + 2];
              count++;
            }
          }
        }

        uint8_t expected_r = (uint8_t)(sum_r / count);
        uint8_t expected_g = (uint8_t)(sum_g / count);
        uint8_t expected_b = (uint8_t)(sum_b / count);

        int out_idx = (row * width + col) * channels;
        uint8_t actual_r = buf_out[out_idx + 0];
        uint8_t actual_g = buf_out[out_idx + 1];
        uint8_t actual_b = buf_out[out_idx + 2];

        if (founding::rgb_diff(actual_r, actual_g, actual_b, expected_r,
                               expected_g, expected_b)) {
          founding::log(
              founding::LogColor::Red,
              fmt::format(
                  "Mismatch at [{}, {}]: R exp={} got={}, G exp={} got={}, B "
                  "exp={} got={} (count={})",
                  row, col, (int)expected_r, (int)actual_r, (int)expected_g,
                  (int)actual_g, (int)expected_b, (int)actual_b, count));
          return 1;
        }
      }
    }

    founding::log(founding::LogColor::Green, "Pass");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
