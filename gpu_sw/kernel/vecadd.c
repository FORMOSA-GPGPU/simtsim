#include "usc_macro.h"
#include "usc_type.h"

void vecadd(uint64_t *C, uint64_t *A, uint64_t *B, uint64_t N) {
  int tid = get_global_id(0);
  if (tid < N) {
    C[tid] = A[tid] + B[tid];
  }
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  vecadd(
    (uint64_t *)argv[0],
    (uint64_t *)argv[1],
    (uint64_t *)argv[2],
    (uint64_t)argv[3]
  );
  /* clang-format on */
}
