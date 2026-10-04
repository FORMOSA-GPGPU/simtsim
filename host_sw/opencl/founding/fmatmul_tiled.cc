#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <cmath>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
#define TILE_SIZE 8
__kernel void fmatmul(__global float *C, __global const float *A,
                      __global const float *B, int M, int N, int K) {
  int row_local = get_local_id(1);
  int col_local = get_local_id(0);

  int row_global = get_global_id(1);
  int col_global = get_global_id(0);
  __local float tile_A[TILE_SIZE][TILE_SIZE];
  __local float tile_B[TILE_SIZE][TILE_SIZE];

  float sum = 0.0f;
  int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

  for(int t = 0; t < num_tiles; t++) {
    /* Load tile */
    int col_tile = t * TILE_SIZE + col_local;
    int row_tile = t * TILE_SIZE + row_local;

    if (row_global < M && col_tile < K) {
      tile_A[row_local][col_local] = A[row_global * K + col_tile];
    } else {
      tile_A[row_local][col_local] = 0.0f;
    }

    if (row_tile < K && col_global < N) {
      tile_B[row_local][col_local] = B[row_tile * N + col_global];
    } else {
      tile_B[row_local][col_local] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    for(int k = 0; k < TILE_SIZE; k++) {
      sum += tile_A[row_local][k] * tile_B[k][col_local];
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (row_global < M && col_global < N) {
    C[row_global * N + col_global] = sum;
  }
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
