#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void fvecadd(__global float *C, __global const float *A,
                      __global const float *B, int N) {
  int tid = get_global_id(0);
  if (tid < N) {
    C[tid] = A[tid] + B[tid];
  }
}
)ocl";

static constexpr int GLOBAL_SIZE = 128;
static constexpr int N = GLOBAL_SIZE - 2;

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

    cl::Kernel kernel(program, "fvecadd");

    /* Initialize host data */
    auto buf = std::make_unique<float[]>(N);
    for (int i = 0; i < N; i++) {
      buf[i] = static_cast<float>(i);
    }

    /* Create buffers */
    cl::Buffer buf_a(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * N, buf.get());
    cl::Buffer buf_b(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                     sizeof(float) * N, buf.get());
    cl::Buffer buf_c(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * N);

    kernel.setArg(0, buf_c);
    kernel.setArg(1, buf_a);
    kernel.setArg(2, buf_b);
    kernel.setArg(3, N);

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(GLOBAL_SIZE),
                               cl::NDRange(GLOBAL_SIZE));

    /* Read result */
    auto ans = std::make_unique<float[]>(N);
    queue.enqueueReadBuffer(buf_c, CL_TRUE, 0, sizeof(float) * N, ans.get());

    /* Verify */
    bool ok = true;
    for (int i = 0; i < N; i++) {
      if (ans[i] != buf[i] * 2.0f) {
        founding::log(founding::LogColor::Red,
                      fmt::format("Mismatch at {}: got {}, expected {}", i,
                                  ans[i], buf[i] * 2.0f));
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
