#include "usc_macro.h"
#include "usc_type.h"

void fvecadd(float *C, float *A, float *B, uint64_t N) {
  int tid = get_global_id(0);
  if (tid < N) {
    C[tid] = A[tid] + B[tid];
  }
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  fvecadd(
    (float *)argv[0],
    (float *)argv[1],
    (float *)argv[2],
    (uint64_t)argv[3]
  );
  /* clang-format on */
}
