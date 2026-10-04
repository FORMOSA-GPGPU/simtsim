/* CUDA port of host_sw/opencl/founding/fmatmul.cc for the GPUOcelot baseline.
   Same kernel, same 512x512x512 problem, same 8x8 work group, same inputs and
   same verification. */

#include <cmath>
#include <cstdio>
#include <memory>

#include "common/bench.h"

__global__ void fmatmul(float *C, const float *A, const float *B, int M, int N,
                        int K) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col >= N || row >= M) return;

  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    sum += A[row * K + k] * B[k * N + col];
  }
  C[row * N + col] = sum;
}

static constexpr int M = 512;
static constexpr int N = 512;
static constexpr int K = 512;

int main() {
  ocelot_bench::init();

  const int size_a = M * K;
  const int size_b = K * N;
  const int size_c = M * N;

  auto buf_a = std::make_unique<float[]>(size_a);
  auto buf_b = std::make_unique<float[]>(size_b);
  auto buf_c = std::make_unique<float[]>(size_c);

  for (int i = 0; i < size_a; i++) {
    buf_a[i] = static_cast<float>(i);
  }
  for (int i = 0; i < size_b; i++) {
    buf_b[i] = static_cast<float>(i);
  }

  float *d_a, *d_b, *d_c;
  cudaMalloc((void **)&d_a, sizeof(float) * size_a);
  cudaMalloc((void **)&d_b, sizeof(float) * size_b);
  cudaMalloc((void **)&d_c, sizeof(float) * size_c);

  cudaMemcpy(d_a, buf_a.get(), sizeof(float) * size_a, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, buf_b.get(), sizeof(float) * size_b, cudaMemcpyHostToDevice);

  printf("Launching fmatmul (%dx%dx%d)\n", M, N, K);

  dim3 block(8, 8);
  dim3 grid(N / 8, M / 8);

  ocelot_bench::begin();
  fmatmul<<<grid, block>>>(d_c, d_a, d_b, M, N, K);
  ocelot_bench::end();

  cudaMemcpy(buf_c.get(), d_c, sizeof(float) * size_c, cudaMemcpyDeviceToHost);

  printf("Start verification\n");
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
        printf("Mismatch at [%d,%d]: got %f, expected %f\n", row, col, gpu_val,
               sum);
        return 1;
      }
    }
  }

  ocelot_bench::report();
  printf("Pass\n");

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  return 0;
}
