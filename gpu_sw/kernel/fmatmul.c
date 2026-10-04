#include "usc_macro.h"
#include "usc_type.h"

void fmatmul(float *C, float *A, float *B, const int M, const int N,
             const int K) {
  int col = get_global_id(0);
  int row = get_global_id(1);
  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    int indexA = row * K + k;
    int indexB = k * N + col;
    sum += A[indexA] * B[indexB];
  }

  C[row * N + col] = sum;
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  fmatmul(
    (float *)argv[0],
    (float *)argv[1],
    (float *)argv[2],
    (int)argv[3],
    (int)argv[4],
    (int)argv[5]
  );
  /* clang-format on */
}
