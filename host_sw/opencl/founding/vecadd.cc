#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <array>
#include <string>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void vecadd(__global const float *a, __global const float *b,
                     __global float *c) {
  int i = get_global_id(0);
  c[i] = a[i] + b[i];
}
)ocl";

static constexpr int N = 1024;

int main() {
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

    cl::Kernel kernel(program, "vecadd");

    /* Initialize host data */
    std::array<float, N> a, b, c;
    for (int i = 0; i < N; i++) {
      a[i] = static_cast<float>(i);
      b[i] = static_cast<float>(N - i);
    }

    /* Create buffers */
    cl::Buffer buf_a(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * N, a.data());
    cl::Buffer buf_b(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * N, b.data());
    cl::Buffer buf_c(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * N);

    /* Set kernel arguments and enqueue */
    kernel.setArg(0, buf_a);
    kernel.setArg(1, buf_b);
    kernel.setArg(2, buf_c);

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(N),
                               cl::NDRange(32));

    /* Read result */
    queue.enqueueReadBuffer(buf_c, CL_TRUE, 0, sizeof(float) * N, c.data());

    /* Verify */
    bool ok = true;
    for (int i = 0; i < N; i++) {
      if (c[i] != a[i] + b[i]) {
        founding::log(founding::LogColor::Red,
                      fmt::format("Mismatch at {}: got {}, expected {}", i,
                                  c[i], a[i] + b[i]));
        ok = false;
      }
    }

    if (ok) {
      founding::log(founding::LogColor::Green, "Pass");
    }

    return ok ? 0 : 1;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
