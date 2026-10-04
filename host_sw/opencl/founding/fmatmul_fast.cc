#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <cmath>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void fmatmul(__global float *C, __global const float *A,
                      __global const float *B, int M, int N, int K) {
  int col = get_global_id(0);
  int row = get_global_id(1);

  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    sum += A[row * K + k] * B[k * N + col];
  }
  C[row * N + col] = sum;
}
)ocl";

static constexpr int M = 512;
static constexpr int N = 512;
static constexpr int K = 512;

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

    cl::Kernel kernel(program, "fmatmul");

    const int size_a = M * K;
    const int size_b = K * N;
    const int size_c = M * N;

    auto buf_a = std::make_unique<float[]>(size_a);
    auto buf_b = std::make_unique<float[]>(size_b);

    for (int i = 0; i < size_a; i++) {
      buf_a[i] = static_cast<float>(i);
    }
    for (int i = 0; i < size_b; i++) {
      buf_b[i] = static_cast<float>(i);
    }

    /* Create buffers */
    cl::Buffer cl_a(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * size_a, buf_a.get());
    cl::Buffer cl_b(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * size_b, buf_b.get());
    cl::Buffer cl_c(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * size_c);

    kernel.setArg(0, cl_c);
    kernel.setArg(1, cl_a);
    kernel.setArg(2, cl_b);
    kernel.setArg(3, M);
    kernel.setArg(4, N);
    kernel.setArg(5, K);

    founding::log(founding::LogColor::Yellow,
                  fmt::format("Launching fmatmul ({}x{}x{})", M, N, K));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(N, M),
                               cl::NDRange(8, 8));

    auto buf_c = std::make_unique<float[]>(size_c);
    queue.enqueueReadBuffer(cl_c, CL_TRUE, 0, sizeof(float) * size_c,
                            buf_c.get());

    /* Verify against CPU reference */
    founding::log(founding::LogColor::Yellow, "Start verification");
    for (int row = 0; row < M; row++) {
      for (int col = 0; col < N; col++) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
          sum += buf_a[row * K + k] * buf_b[k * N + col];
        }
        float gpu_val = buf_c[row * N + col];
        float relative_error =
            std::abs(gpu_val - sum) / std::max(std::abs(sum), 1.0f);
        if (relative_error > 0.0001f) {
          founding::log(founding::LogColor::Red,
                        fmt::format("Mismatch at [{},{}]: got {}, expected {}",
                                    row, col, gpu_val, sum));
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
