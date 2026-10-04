#include "usc_macro.h"
#include "usc_type.h"

void atomic(uint64_t *counter, uint64_t N) {
  int tid = get_global_id(0);
  if (tid < N) {
    for (int i = 0; i < 10; i++) {
      amoadd_d(counter, 1);
    }
  }
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  atomic(
    (uint64_t*)argv[0],
    (uint64_t)argv[1]
  );
  /* clang-format on */
}
