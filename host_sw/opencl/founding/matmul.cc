#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <algorithm>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void matmul(__global ulong *C, __global const ulong *A,
                     __global const ulong *B, int M, int N, int K) {
  int col = get_global_id(0);
  int row = get_global_id(1);

  if (col >= N || row >= M) return;

  ulong sum = 0;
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

    cl::Kernel kernel(program, "matmul");

    const int size_a = M * K;
    const int size_b = K * N;
    const int size_c = M * N;

    auto buf_a = std::make_unique<uint64_t[]>(size_a);
    auto buf_b = std::make_unique<uint64_t[]>(size_b);

    for (int i = 0; i < size_a; i++) {
      buf_a[i] = static_cast<uint64_t>(i);
    }
    for (int i = 0; i < size_b; i++) {
      buf_b[i] = static_cast<uint64_t>(i);
    }

    /* Create buffers */
    cl::Buffer cl_a(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(uint64_t) * size_a, buf_a.get());
    cl::Buffer cl_b(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(uint64_t) * size_b, buf_b.get());
    cl::Buffer cl_c(ctx, CL_MEM_WRITE_ONLY, sizeof(uint64_t) * size_c);

    kernel.setArg(0, cl_c);
    kernel.setArg(1, cl_a);
    kernel.setArg(2, cl_b);
    kernel.setArg(3, M);
    kernel.setArg(4, N);
    kernel.setArg(5, K);

    founding::log(founding::LogColor::Yellow,
                  fmt::format("Launching matmul ({}x{}x{})", M, N, K));

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(N, M),
                               cl::NDRange(8, 8));

    auto buf_c = std::make_unique<uint64_t[]>(size_c);
    queue.enqueueReadBuffer(cl_c, CL_TRUE, 0, sizeof(uint64_t) * size_c,
                            buf_c.get());

    /* Verify against CPU reference */
    founding::log(founding::LogColor::Yellow, "Start verification");

    /* Compute reference in ikj order for cache-friendly contiguous access */
    auto ref_c = std::make_unique<uint64_t[]>(size_c);
    std::fill(ref_c.get(), ref_c.get() + size_c, uint64_t{0});
#pragma omp parallel for
    for (int row = 0; row < M; row++) {
      for (int k = 0; k < K; k++) {
        uint64_t a = buf_a[row * K + k];
        const uint64_t *b_row = &buf_b[k * N];
        uint64_t *c_row = &ref_c[row * N];
        for (int col = 0; col < N; col++) {
          c_row[col] += a * b_row[col];
        }
      }
    }

    for (int i = 0; i < size_c; i++) {
      if (buf_c[i] != ref_c[i]) {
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
