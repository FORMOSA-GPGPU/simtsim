#pragma once
#include <immintrin.h>

#include <type_traits>

#include "execute.h"
#include "if_mem.h"
#include "simt.h"

/* Number of 4-lane __m256i chunks that make up one warp-wide register */
constexpr int kNumChunks = NUM_THREADS / 4;

/* All-lanes-active mask; avoids the 1 << 64 shift at warp size 64 */
constexpr uint64_t kFullWarpMask =
    (NUM_THREADS == 64) ? ~0ull : ((1ull << NUM_THREADS) - 1);

/* Warp-wide mask storage. At warp size 4 this is uint8_t, layout-identical
 * to __mmask8, so the 4-lane interpreter ops compile unchanged. */
using vmask_t = std::conditional_t<
    NUM_THREADS <= 8, uint8_t,
    std::conditional_t<
        NUM_THREADS == 16, uint16_t,
        std::conditional_t<NUM_THREADS == 32, uint32_t, uint64_t>>>;

#if NUM_THREADS == 4
/* Keep the exact historical layout and type so the SIMD interpreter ops
 * operate on VectorRegister fields directly */
using VReg = __m256i;
#else
/* Chunked warp register: chunk ci holds lanes [4*ci, 4*ci+3]. Only the
 * AOT SIMD path uses VectorRegister at this width. Aligned to the full
 * register size because the emitted IR loads <NUM_THREADS x i64> at the
 * vector type's ABI alignment. */
struct alignas(NUM_THREADS * 8) VReg {
  __m256i c[kNumChunks];
};
#endif

/* AOTSIMDBuilder emits loads/stores against this layout via offsetof */
static_assert(sizeof(VReg) == NUM_THREADS * 8);

/* VectorRegister will take control of the warp regs when it is intialized and
 * transfer back the updated registers when destroyed */
class VectorRegister {
 public:
  VectorRegister() = delete;
  explicit VectorRegister(Warp &w);
  ~VectorRegister();

  VReg &gpr(int idx);
  VReg &pc();
  VReg &mscratch();
  VReg &mepc();
  VReg &mcause();
  VReg &mtval();
  VReg &mhartid();
  VReg &prio();
  VReg &minstret();
  vmask_t &amask();
  vmask_t &bmask();
  vmask_t &dmask();
  uint8_t *dmi();
  const StackRemapper &remapper() const;

  uint64_t renew_mask_and_pc();

 private:
  /* Warp CSR */
  VReg mscratch_;
  VReg mepc_;
  VReg mcause_;
  VReg mtval_;
  /* Thread CSR */
  VReg fcsr_;
  VReg prio_;
  VReg mhartid_;

  VReg pc_;
  vmask_t amask_;
  vmask_t bmask_;
  vmask_t dmask_;
  VReg gpr_[32];

  uint8_t *dmi_;
  /* Exposed for AOT */
  IF_MEM *mem_if_;
  StackRemapper remapper_;

  /* Reference warp */
  Warp *warp_;

  friend class AOTSIMDBuilder;
};

typedef ExecResult (*ExecSIMDOp)(VectorRegister &, const RVInstr &);

extern const ExecSIMDOp exec_simd_table[];
