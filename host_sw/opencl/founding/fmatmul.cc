#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void fmatmul(__global float *C, __global const float *A,
                      __global const float *B, int M, int N, int K) {
  int col = get_global_id(0);
  int row = get_global_id(1);

  if (col >= N || row >= M) return;

  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    sum += A[row * K + k] * B[k * N + col];
  }
  C[row * N + col] = sum;
}
)ocl";

static constexpr int kDefaultM = 512;
static constexpr int kDefaultN = 512;
static constexpr int kDefaultK = 512;
static constexpr int kDefaultLocalX = 8;
static constexpr int kDefaultLocalY = 8;

int main(int argc, char **argv) {
  /* Parse optional M N K dimensions and local size, otherwise use defaults */
  int M = kDefaultM;
  int N = kDefaultN;
  int K = kDefaultK;
  int local_x = kDefaultLocalX;
  int local_y = kDefaultLocalY;
  if (argc == 4 || argc == 6) {
    M = std::atoi(argv[1]);
    N = std::atoi(argv[2]);
    K = std::atoi(argv[3]);
  } else if (argc != 1) {
    founding::log(founding::LogColor::Red,
                  fmt::format("Usage: {} [M N K [LOCAL_X LOCAL_Y]]", argv[0]));
    return 1;
  }
  if (argc == 6) {
    local_x = std::atoi(argv[4]);
    local_y = std::atoi(argv[5]);
  }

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
#ifdef USE_HOST_CL
    cl::CommandQueue queue(ctx, device, CL_QUEUE_PROFILING_ENABLE);
#else
    cl::CommandQueue queue(ctx, device);
#endif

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
                  fmt::format("Launching fmatmul ({}x{}x{}) local ({}x{})", M,
                              N, K, local_x, local_y));

    /* Round the global size up to a multiple of the local size, the kernel
       discards the out-of-range threads */
    const size_t global_x = ((N + local_x - 1) / local_x) * local_x;
    const size_t global_y = ((M + local_y - 1) / local_y) * local_y;

#ifdef USE_HOST_CL
    cl::Event ev;
    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(global_x, global_y),
                               cl::NDRange(local_x, local_y), nullptr, &ev);
    queue.finish();
    cl_ulong t_start, t_end;
    ev.getProfilingInfo(CL_PROFILING_COMMAND_START, &t_start);
    ev.getProfilingInfo(CL_PROFILING_COMMAND_END, &t_end);
    fmt::print("kernel_time:{}\n", t_end - t_start);
#else
    queue.enqueueNDRangeKernel(kernel, cl::NullRange,
                               cl::NDRange(global_x, global_y),
                               cl::NDRange(local_x, local_y));
#endif

    auto buf_c = std::make_unique<float[]>(size_c);
    queue.enqueueReadBuffer(cl_c, CL_TRUE, 0, sizeof(float) * size_c,
                            buf_c.get());

    /* Verify against CPU reference */
    founding::log(founding::LogColor::Yellow, "Start verification");

    /* Compute reference in ikj order for cache-friendly contiguous access */
    auto ref_c = std::make_unique<float[]>(size_c);
    std::fill(ref_c.get(), ref_c.get() + size_c, 0.0f);
#pragma omp parallel for
    for (int row = 0; row < M; row++) {
      for (int k = 0; k < K; k++) {
        float a = buf_a[row * K + k];
        const float *b_row = &buf_b[k * N];
        float *c_row = &ref_c[row * N];
        for (int col = 0; col < N; col++) {
          c_row[col] += a * b_row[col];
        }
      }
    }

    for (int i = 0; i < size_c; i++) {
      float relative_error =
          std::abs(buf_c[i] - ref_c[i]) / std::max(std::abs(ref_c[i]), 1.0f);
      if (relative_error > 0.0001f) {
        founding::log(founding::LogColor::Red,
                      fmt::format("Mismatch at [{},{}]: got {}, expected {}",
                                  i / N, i % N, buf_c[i], ref_c[i]));
        return 1;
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
