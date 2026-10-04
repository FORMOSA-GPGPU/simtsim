#include "usc_macro.h"
#include "usc_type.h"

void matmul(uint64_t *C, uint64_t *A, uint64_t *B, const int M, const int N,
            const int K) {
  int col = get_global_id(0);
  int row = get_global_id(1);
  uint64_t sum = 0;
  for (int k = 0; k < K; k++) {
    int indexA = row * K + k;
    int indexB = k * N + col;
    sum += A[indexA] * B[indexB];
  }

  C[row * N + col] = sum;
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  matmul(
    (uint64_t *)argv[0],
    (uint64_t *)argv[1],
    (uint64_t *)argv[2],
    (int)argv[3],
    (int)argv[4],
    (int)argv[5]
  );
  /* clang-format on */
}
