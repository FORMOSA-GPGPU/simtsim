#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cuda/decode.cuh"
#include "cuda/execute.cuh"
#include "cuda/thread_context.h"
#include "decode.h"
#include "execute.h"
#include "if_mem.h"
#include "instr.h"
#include "simt.h"

/* =========================================================================
 * Null memory interface (arithmetic tests do not access memory)
 * ========================================================================= */

/* backed memory interface (used by load/store and atomic tests) */
struct BackedMem : IF_MEM {
  static constexpr size_t SIZE = 4096;
  uint8_t buf_[SIZE];

  BackedMem() {
    for (size_t i = 0; i < SIZE; i++) buf_[i] = static_cast<uint8_t>(i & 0xFF);
    dmi = buf_;
  }

  int64_t ld(uint64_t addr) override {
    return *reinterpret_cast<int64_t *>(&buf_[addr]);
  }
  int64_t lw(uint64_t addr) override {
    return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&buf_[addr]));
  }
  int64_t lh(uint64_t addr) override {
    return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&buf_[addr]));
  }
  int64_t lb(uint64_t addr) override {
    return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&buf_[addr]));
  }
  uint64_t lwu(uint64_t addr) override {
    return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&buf_[addr]));
  }
  uint64_t lhu(uint64_t addr) override {
    return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&buf_[addr]));
  }
  uint64_t lbu(uint64_t addr) override {
    return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&buf_[addr]));
  }
  void sd(uint64_t addr, uint64_t value) override {
    *reinterpret_cast<uint64_t *>(&buf_[addr]) = value;
  }
  void sw(uint64_t addr, uint32_t value) override {
    *reinterpret_cast<uint32_t *>(&buf_[addr]) = value;
  }
  void sh(uint64_t addr, uint16_t value) override {
    *reinterpret_cast<uint16_t *>(&buf_[addr]) = value;
  }
  void sb(uint64_t addr, uint8_t value) override {
    *reinterpret_cast<uint8_t *>(&buf_[addr]) = value;
  }
};

/* =========================================================================
 * Instruction encoding helpers
 * ========================================================================= */

static constexpr uint8_t RD = 8;
static constexpr uint8_t RS1 = 1;
static constexpr uint8_t RS2 = 2;
static constexpr uint8_t RS3 = 3;

static constexpr uint8_t OP_INT = 0x33;
static constexpr uint8_t OP_IMM = 0x13;
static constexpr uint8_t OP_INT32 = 0x3B;
static constexpr uint8_t OP_IMM32 = 0x1B;
static constexpr uint8_t OP_FMADD = 0x43;
static constexpr uint8_t OP_FMSUB = 0x47;
static constexpr uint8_t OP_FNMADD = 0x4F;
static constexpr uint8_t OP_FNMSUB = 0x4B;

static uint32_t encode_r_type(uint8_t f7, uint8_t rs2, uint8_t rs1, uint8_t f3,
                              uint8_t rd, uint8_t op) {
  return (uint32_t(f7) << 25) | (uint32_t(rs2) << 20) | (uint32_t(rs1) << 15) |
         (uint32_t(f3) << 12) | (uint32_t(rd) << 7) | uint32_t(op);
}

static uint32_t encode_i_type(uint16_t imm12, uint8_t rs1, uint8_t f3,
                              uint8_t rd, uint8_t op) {
  return (uint32_t(imm12 & 0xFFFu) << 20) | (uint32_t(rs1) << 15) |
         (uint32_t(f3) << 12) | (uint32_t(rd) << 7) | uint32_t(op);
}

static uint32_t encode_op_fp(uint8_t f7, uint8_t rs2, uint8_t rs1, uint8_t rm,
                             uint8_t rd) {
  return (uint32_t(f7) << 25) | (uint32_t(rs2) << 20) | (uint32_t(rs1) << 15) |
         (uint32_t(rm) << 12) | (uint32_t(rd) << 7) | 0x53u;
}

static uint32_t encode_fma(uint8_t rs3, uint8_t f2, uint8_t rs2, uint8_t rs1,
                           uint8_t rm, uint8_t rd, uint8_t op) {
  return (uint32_t(rs3) << 27) | (uint32_t(f2) << 25) | (uint32_t(rs2) << 20) |
         (uint32_t(rs1) << 15) | (uint32_t(rm) << 12) | (uint32_t(rd) << 7) |
         uint32_t(op);
}

// AMO-type:  funct5[31:27] | aq[26] | rl[25] | rs2[24:20] | rs1[19:15] |
//            funct3[14:12] | rd[11:7] | opcode[6:0]
static uint32_t encode_amo(uint8_t funct5, uint8_t rs2, uint8_t rs1,
                           uint8_t funct3, uint8_t rd, uint8_t opcode) {
  return (uint32_t(funct5) << 27) | (uint32_t(rs2) << 20) |
         (uint32_t(rs1) << 15) | (uint32_t(funct3) << 12) |
         (uint32_t(rd) << 7) | uint32_t(opcode);
}

/* =========================================================================
 * Float bit-cast helpers and fclass constants
 * ========================================================================= */

static inline uint32_t F32(float v) {
  uint32_t b;
  __builtin_memcpy(&b, &v, 4);
  return b;
}

static inline uint64_t F64(double v) {
  uint64_t b;
  __builtin_memcpy(&b, &v, 8);
  return b;
}

static constexpr uint32_t F32_POS_INF = 0x7F800000u;
static constexpr uint32_t F32_QNAN = 0x7FC00000u;
static constexpr uint32_t F32_POS_ZERO = 0x00000000u;

/* =========================================================================
 * Warp setup functions (mirrors of simd_inst_test.cc)
 * ========================================================================= */

using SetupFn = void (*)(Warp &);

/* f32 basic: x1=a, x2=b, x3=c  (all results exactly representable)
 *   thread 0: a= 2, b= 4, c= 3
 *   thread 1: a= 4, b=-2, c= 3
 *   thread 2: a=-8, b= 4, c= 2
 *   thread 3: a= 1, b=-2, c=-4 */
static void setup_f32_basic(Warp &w) {
  w.gpr(0, 1) = F32(0.0f);
  w.gpr(1, 1) = 0x80000000u;
  w.gpr(2, 1) = 0x00800000u;
  w.gpr(3, 1) = F32(16777216.0f);

  w.gpr(0, 2) = 0x80000000u;
  w.gpr(1, 2) = F32(0.0f);
  w.gpr(2, 2) = 0x00000001u;
  w.gpr(3, 2) = F32(-1.0f);

  w.gpr(0, 3) = F32(1.0f);
  w.gpr(1, 3) = F32(-1.0f);
  w.gpr(2, 3) = F32(1.0f);
  w.gpr(3, 3) = F32(-1.0f);
}

/* f64 basic: same values as f32 basic stored as double */
static void setup_f64_basic(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = 0x0010000000000000ULL;
  w.gpr(3, 1) = F64(9007199254740992.0);

  w.gpr(0, 2) = 0x8000000000000000ULL;
  w.gpr(1, 2) = F64(0.0);
  w.gpr(2, 2) = 0x0000000000000001ULL;
  w.gpr(3, 2) = F64(-1.0);

  w.gpr(0, 3) = F64(1.0);
  w.gpr(1, 3) = F64(-1.0);
  w.gpr(2, 3) = F64(1.0);
  w.gpr(3, 3) = F64(-1.0);
}

static void setup_f32_sqrt(Warp &w) {
  w.gpr(0, 1) = F32(0.0f);
  w.gpr(1, 1) = 0x80000000u;
  w.gpr(2, 1) = F32(4.0f);
  w.gpr(3, 1) = F32(1.0f / 0.0f);
}

static void setup_f64_sqrt(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = F64(4.0);
  w.gpr(3, 1) = F64(1.0 / 0.0);
}

static void setup_f32_fclass(Warp &w) {
  w.gpr(0, 1) = F32(1.0f);    /* +normal -> bit 6 */
  w.gpr(1, 1) = F32_POS_INF;  /* +inf    -> bit 7 */
  w.gpr(2, 1) = F32_QNAN;     /* qNaN    -> bit 9 */
  w.gpr(3, 1) = F32_POS_ZERO; /* +0      -> bit 4 */
}

static void setup_f32_to_int(Warp &w) {
  w.gpr(0, 1) = F32(0.0f);
  w.gpr(1, 1) = F32(-1.0f);
  w.gpr(2, 1) = F32(2147483520.0f);
  w.gpr(3, 1) = F32(-2147483648.0f);
}

static void setup_f64_to_int(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = F64(-1.0);
  w.gpr(2, 1) = F64(2147483647.0);
  w.gpr(3, 1) = F64(-2147483648.0);
}

static void setup_int_regs(Warp &w) {
  w.gpr(0, 1) = 0;
  w.gpr(1, 1) = static_cast<uint64_t>(-1LL);
  w.gpr(2, 1) = 0x01000001ULL;
  w.gpr(3, 1) = 0x8000000000000000ULL;
}

/* Rounding mode test values: half-way between consecutive floats */
static void setup_f32_rounding(Warp &w) {
  w.gpr(0, 1) = F32(1.5f);
  w.gpr(1, 1) = F32(2.5f);
  w.gpr(2, 1) = F32(-1.5f);
  w.gpr(3, 1) = F32(-2.5f);
}

static void setup_f64_rounding(Warp &w) {
  w.gpr(0, 1) = F64(1.5);
  w.gpr(1, 1) = F64(2.5);
  w.gpr(2, 1) = F64(-1.5);
  w.gpr(3, 1) = F64(-2.5);
}

/* Arithmetic rounding: values exactly halfway between representable floats */
static void setup_f32_add_rounding(Warp &w) {
  w.gpr(0, 1) = F32(1.0f);
  w.gpr(0, 2) = F32(5.9604644775390625e-8f);

  w.gpr(1, 1) = F32(1.0f + 1.1920928955078125e-7f);
  w.gpr(1, 2) = F32(5.9604644775390625e-8f);

  w.gpr(2, 1) = F32(-1.0f);
  w.gpr(2, 2) = F32(-5.9604644775390625e-8f);

  w.gpr(3, 1) = F32(-1.0f - 1.1920928955078125e-7f);
  w.gpr(3, 2) = F32(-5.9604644775390625e-8f);
}

static void setup_f64_add_rounding(Warp &w) {
  w.gpr(0, 1) = F64(1.0);
  w.gpr(0, 2) = F64(5.551115123125783e-17);

  w.gpr(1, 1) = F64(1.0 + 2.220446049250313e-16);
  w.gpr(1, 2) = F64(5.551115123125783e-17);

  w.gpr(2, 1) = F64(-1.0);
  w.gpr(2, 2) = F64(-5.551115123125783e-17);

  w.gpr(3, 1) = F64(-1.0 - 2.220446049250313e-16);
  w.gpr(3, 2) = F64(-5.551115123125783e-17);
}

static void setup_int_basic(Warp &w) {
  w.gpr(0, 1) = 0x7FFFFFFFFFFFFFFFULL;
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = static_cast<uint64_t>(-8LL);
  w.gpr(3, 1) = 0xFFFFFFFF00000000ULL;

  w.gpr(0, 2) = 1;
  w.gpr(1, 2) = 2;
  w.gpr(2, 2) = static_cast<uint64_t>(-1LL);
  w.gpr(3, 2) = 63;
}

static void setup_f64_for_s2d(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = 0x0010000000000000ULL;
  w.gpr(3, 1) = F64(1.0 / 0.0);
}

static void setup_f32_for_d2s(Warp &w) {
  w.gpr(0, 1) = F32(0.0f);
  w.gpr(1, 1) = 0x80000000u;
  w.gpr(2, 1) = 0x00800000u;
  w.gpr(3, 1) = F32(1.0f / 0.0f);
}

static void setup_czero(Warp &w) {
  w.gpr(0, 1) = 0x111; w.gpr(0, 2) = 0;
  w.gpr(1, 1) = 0x222; w.gpr(1, 2) = 1;
  w.gpr(2, 1) = 0x333; w.gpr(2, 2) = 0;
  w.gpr(3, 1) = 0x444; w.gpr(3, 2) = 0x555;
}

static void setup_amo(Warp &w) {
  w.gpr(0, 1) = 0; w.gpr(0, 2) = 0x10;
  w.gpr(1, 1) = 8; w.gpr(1, 2) = 0x20;
  w.gpr(2, 1) = 16; w.gpr(2, 2) = 0x30;
  w.gpr(3, 1) = 24; w.gpr(3, 2) = 0x40;
}

/* =========================================================================
 * Warp initialisation
 * ========================================================================= */

static BackedMem g_backed_mem;

static void init_warp(Warp &w, SetupFn setup) {
  w.set_dmem_if(&g_backed_mem);
  w.dmi() = g_backed_mem.buf_;
  w.amask() = {1, 1, 1, 1};
  for (int t = 0; t < NUM_THREADS; t++) {
    w.pc(t) = 0;
    w.fcsr(t) = 0;
  }
  for (int r = 0; r < 32; r++) {
    for (int t = 0; t < NUM_THREADS; t++) {
      w.gpr(t, r) = 0;
    }
  }
  setup(w);
}

/* =========================================================================
 * CUDA kernel: execute one instruction on NUM_THREADS virtual threads
 * ========================================================================= */

__global__ void cuda_inst_kernel(cuda::ThreadContext *ctxs,
                                  uint32_t word) {
  int tid = threadIdx.x;
  cuda::RVInstr instr;
  cuda::decode(instr, word);
  cuda::exec_instr(ctxs[tid], instr);
}

/* =========================================================================
 * Test runner: CPU reference warp vs CUDA kernel
 * ========================================================================= */

static bool is_nan_bits(uint64_t v) {
  if ((v & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
      (v & 0x000FFFFFFFFFFFFFULL) != 0) {
    return true;
  }
  uint32_t lo = static_cast<uint32_t>(v);
  return (lo & 0x7F800000U) == 0x7F800000U && (lo & 0x007FFFFFU) != 0;
}

static bool has_float_result(InstrType type) {
  switch (type) {
    case FADD_S:
    case FSUB_S:
    case FMUL_S:
    case FDIV_S:
    case FSQRT_S:
    case FMADD_S:
    case FMSUB_S:
    case FNMADD_S:
    case FNMSUB_S:
    case FSGNJ_S:
    case FSGNJN_S:
    case FSGNJX_S:
    case FMIN_S:
    case FMAX_S:
    case FCVT_S_W:
    case FCVT_S_WU:
    case FCVT_S_L:
    case FCVT_S_LU:
    case FCVT_S_D:
    case FADD_D:
    case FSUB_D:
    case FMUL_D:
    case FDIV_D:
    case FSQRT_D:
    case FMADD_D:
    case FMSUB_D:
    case FNMADD_D:
    case FNMSUB_D:
    case FSGNJ_D:
    case FSGNJN_D:
    case FSGNJX_D:
    case FMIN_D:
    case FMAX_D:
    case FCVT_D_W:
    case FCVT_D_WU:
    case FCVT_D_L:
    case FCVT_D_LU:
    case FCVT_D_S:
      return true;
    default:
      return false;
  }
}

#define CHECK_CUDA(call)                                               \
  do {                                                                 \
    cudaError_t err = call;                                            \
    if (err != cudaSuccess) {                                          \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(err));                                \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

static int run_test(const char *name, uint32_t word, SetupFn setup) {
  /* separate backing stores so CUDA and scalar paths do not share memory */
  BackedMem ref_mem;
  BackedMem cuda_mem;

  /* CPU reference */
  Warp ref_warp(nullptr);
  init_warp(ref_warp, setup);
  ref_warp.set_dmem_if(&ref_mem);

  RVInstr ref_instr;
  decode(&ref_instr, word);
  exec_table[static_cast<int>(ref_instr.type())](ref_warp, ref_instr);

  /* Build CUDA contexts from the same initial GPR state */
  Warp init_warp_snap(nullptr);
  init_warp(init_warp_snap, setup);

  cuda::ThreadContext h_ctxs[NUM_THREADS] = {};
  uint8_t *d_mem = nullptr;
  CHECK_CUDA(cudaMalloc(&d_mem, BackedMem::SIZE));
  CHECK_CUDA(cudaMemcpy(d_mem, cuda_mem.buf_, BackedMem::SIZE,
                        cudaMemcpyHostToDevice));

  for (int t = 0; t < NUM_THREADS; t++) {
    h_ctxs[t].pc = 0;
    h_ctxs[t].mem_base = d_mem;
    for (int r = 0; r < 32; r++) {
      h_ctxs[t].gpr[r] = init_warp_snap.gpr(t, r);
    }
  }

  cuda::ThreadContext *d_ctxs = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ctxs, sizeof(h_ctxs)));
  CHECK_CUDA(cudaMemcpy(d_ctxs, h_ctxs, sizeof(h_ctxs), cudaMemcpyHostToDevice));
  cuda_inst_kernel<<<1, NUM_THREADS>>>(d_ctxs, word);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(h_ctxs, d_ctxs, sizeof(h_ctxs), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(cuda_mem.buf_, d_mem, BackedMem::SIZE,
                        cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_ctxs));
  CHECK_CUDA(cudaFree(d_mem));

  int failures = 0;
  for (int t = 0; t < NUM_THREADS; t++) {
    uint64_t ref_val = ref_warp.gpr(t, RD);
    uint64_t got_val = h_ctxs[t].gpr[RD];
    bool ok;
    if (has_float_result(ref_instr.type()) && is_nan_bits(ref_val)) {
      ok = is_nan_bits(got_val);
    } else {
      ok = (got_val == ref_val);
    }
    if (!ok) {
      printf("  FAIL %s[t%d]: got=0x%016llx ref=0x%016llx\n", name, t,
             (unsigned long long)got_val, (unsigned long long)ref_val);
      failures++;
    }
    if (h_ctxs[t].pc != 4) {
      printf("  FAIL %s[t%d]: pc=%llu expected 4\n", name, t,
             (unsigned long long)h_ctxs[t].pc);
      failures++;
    }
  }

  /* compare backing memory (catches store/atomic correctness) */
  for (size_t b = 0; b < BackedMem::SIZE; b++) {
    if (cuda_mem.buf_[b] != ref_mem.buf_[b]) {
      printf("  FAIL %s: memory mismatch at byte 0x%zx (got=0x%02x ref=0x%02x)\n",
             name, b, cuda_mem.buf_[b], ref_mem.buf_[b]);
      failures++;
      break;
    }
  }

  if (failures == 0) {
    printf("  PASS %s\n", name);
  }
  return failures;
}

/* =========================================================================
 * Main
 * ========================================================================= */

int main() {
  int total = 0;
  int passed = 0;

#define RUN(name, word, setup)              \
  do {                                      \
    total++;                                \
    if (run_test(name, word, setup) == 0) { \
      passed++;                             \
    }                                       \
  } while (0)

  printf("=== CUDA execute.cu arithmetic unit tests ===\n");

  /* ----------------------------------------------------------------------- */
  printf("\n-- Integer arithmetic --\n");
  RUN("add", encode_r_type(0x00, RS2, RS1, 0, RD, OP_INT), setup_int_basic);
  RUN("sub", encode_r_type(0x20, RS2, RS1, 0, RD, OP_INT), setup_int_basic);
  RUN("sll", encode_r_type(0x00, RS2, RS1, 1, RD, OP_INT), setup_int_basic);
  RUN("slt", encode_r_type(0x00, RS2, RS1, 2, RD, OP_INT), setup_int_basic);
  RUN("sltu", encode_r_type(0x00, RS2, RS1, 3, RD, OP_INT), setup_int_basic);
  RUN("xor", encode_r_type(0x00, RS2, RS1, 4, RD, OP_INT), setup_int_basic);
  RUN("srl", encode_r_type(0x00, RS2, RS1, 5, RD, OP_INT), setup_int_basic);
  RUN("sra", encode_r_type(0x20, RS2, RS1, 5, RD, OP_INT), setup_int_basic);
  RUN("or", encode_r_type(0x00, RS2, RS1, 6, RD, OP_INT), setup_int_basic);
  RUN("and", encode_r_type(0x00, RS2, RS1, 7, RD, OP_INT), setup_int_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Integer immediate --\n");
  RUN("addi", encode_i_type(42, RS1, 0, RD, OP_IMM), setup_int_basic);
  RUN("slti", encode_i_type(-5, RS1, 2, RD, OP_IMM), setup_int_basic);
  RUN("sltiu", encode_i_type(5, RS1, 3, RD, OP_IMM), setup_int_basic);
  RUN("xori", encode_i_type(0xAA, RS1, 4, RD, OP_IMM), setup_int_basic);
  RUN("ori", encode_i_type(0x55, RS1, 6, RD, OP_IMM), setup_int_basic);
  RUN("andi", encode_i_type(0x0F, RS1, 7, RD, OP_IMM), setup_int_basic);
  RUN("slli", encode_i_type(1, RS1, 1, RD, OP_IMM), setup_int_basic);
  RUN("srli", encode_i_type(1, RS1, 5, RD, OP_IMM), setup_int_basic);
  RUN("srai", encode_i_type(0x401, RS1, 5, RD, OP_IMM), setup_int_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- 32-bit integer ops --\n");
  RUN("addw", encode_r_type(0x00, RS2, RS1, 0, RD, OP_INT32), setup_int_basic);
  RUN("subw", encode_r_type(0x20, RS2, RS1, 0, RD, OP_INT32), setup_int_basic);
  RUN("sllw", encode_r_type(0x00, RS2, RS1, 1, RD, OP_INT32), setup_int_basic);
  RUN("srlw", encode_r_type(0x00, RS2, RS1, 5, RD, OP_INT32), setup_int_basic);
  RUN("sraw", encode_r_type(0x20, RS2, RS1, 5, RD, OP_INT32), setup_int_basic);
  RUN("addiw", encode_i_type(42, RS1, 0, RD, OP_IMM32), setup_int_basic);
  RUN("slliw", encode_i_type(1, RS1, 1, RD, OP_IMM32), setup_int_basic);
  RUN("srliw", encode_i_type(1, RS1, 5, RD, OP_IMM32), setup_int_basic);
  RUN("sraiw", encode_i_type(0x401, RS1, 5, RD, OP_IMM32), setup_int_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Multiply / divide --\n");
  RUN("mul", encode_r_type(0x01, RS2, RS1, 0, RD, OP_INT), setup_int_basic);
  RUN("mulh", encode_r_type(0x01, RS2, RS1, 1, RD, OP_INT), setup_int_basic);
  RUN("mulhsu", encode_r_type(0x01, RS2, RS1, 2, RD, OP_INT), setup_int_basic);
  RUN("mulhu", encode_r_type(0x01, RS2, RS1, 3, RD, OP_INT), setup_int_basic);
  RUN("div", encode_r_type(0x01, RS2, RS1, 4, RD, OP_INT), setup_int_basic);
  RUN("divu", encode_r_type(0x01, RS2, RS1, 5, RD, OP_INT), setup_int_basic);
  RUN("rem", encode_r_type(0x01, RS2, RS1, 6, RD, OP_INT), setup_int_basic);
  RUN("remu", encode_r_type(0x01, RS2, RS1, 7, RD, OP_INT), setup_int_basic);
  RUN("mulw", encode_r_type(0x01, RS2, RS1, 0, RD, OP_INT32), setup_int_basic);
  RUN("divw", encode_r_type(0x01, RS2, RS1, 4, RD, OP_INT32), setup_int_basic);
  RUN("divuw", encode_r_type(0x01, RS2, RS1, 5, RD, OP_INT32), setup_int_basic);
  RUN("remw", encode_r_type(0x01, RS2, RS1, 6, RD, OP_INT32), setup_int_basic);
  RUN("remuw", encode_r_type(0x01, RS2, RS1, 7, RD, OP_INT32), setup_int_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Zicond extension --\n");
  RUN("czero.eqz", encode_r_type(0x07, RS2, RS1, 5, RD, OP_INT), setup_czero);
  RUN("czero.neq", encode_r_type(0x07, RS2, RS1, 7, RD, OP_INT), setup_czero);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Atomic extension (RV64A) --\n");
  RUN("amoswap.w", encode_amo(0b00001, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amoadd.w", encode_amo(0b00000, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amoxor.w", encode_amo(0b00100, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amoand.w", encode_amo(0b01100, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amoor.w", encode_amo(0b01000, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amomin.w", encode_amo(0b10000, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amomax.w", encode_amo(0b10100, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amominu.w", encode_amo(0b11000, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amomaxu.w", encode_amo(0b11100, RS2, RS1, 0b010, RD, 0x2F), setup_amo);
  RUN("amoswap.d", encode_amo(0b00001, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amoadd.d", encode_amo(0b00000, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amoxor.d", encode_amo(0b00100, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amoand.d", encode_amo(0b01100, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amoor.d", encode_amo(0b01000, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amomin.d", encode_amo(0b10000, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amomax.d", encode_amo(0b10100, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amominu.d", encode_amo(0b11000, RS2, RS1, 0b011, RD, 0x2F), setup_amo);
  RUN("amomaxu.d", encode_amo(0b11100, RS2, RS1, 0b011, RD, 0x2F), setup_amo);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Single-precision arithmetic (rne/rtz/rdn/rup) --\n");
  RUN("fadd.s", encode_op_fp(0x00, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fadd.s.rne", encode_op_fp(0x00, RS2, RS1, 0, RD),
      setup_f32_add_rounding);
  RUN("fadd.s.rtz", encode_op_fp(0x00, RS2, RS1, 1, RD),
      setup_f32_add_rounding);
  RUN("fadd.s.rdn", encode_op_fp(0x00, RS2, RS1, 2, RD),
      setup_f32_add_rounding);
  RUN("fadd.s.rup", encode_op_fp(0x00, RS2, RS1, 3, RD),
      setup_f32_add_rounding);

  RUN("fsub.s", encode_op_fp(0x04, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fsub.s.rne", encode_op_fp(0x04, RS2, RS1, 0, RD),
      setup_f32_add_rounding);
  RUN("fsub.s.rtz", encode_op_fp(0x04, RS2, RS1, 1, RD),
      setup_f32_add_rounding);
  RUN("fsub.s.rdn", encode_op_fp(0x04, RS2, RS1, 2, RD),
      setup_f32_add_rounding);
  RUN("fsub.s.rup", encode_op_fp(0x04, RS2, RS1, 3, RD),
      setup_f32_add_rounding);

  RUN("fmul.s", encode_op_fp(0x08, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fmul.s.rne", encode_op_fp(0x08, RS2, RS1, 0, RD),
      setup_f32_add_rounding);
  RUN("fmul.s.rtz", encode_op_fp(0x08, RS2, RS1, 1, RD),
      setup_f32_add_rounding);
  RUN("fmul.s.rdn", encode_op_fp(0x08, RS2, RS1, 2, RD),
      setup_f32_add_rounding);
  RUN("fmul.s.rup", encode_op_fp(0x08, RS2, RS1, 3, RD),
      setup_f32_add_rounding);

  RUN("fdiv.s", encode_op_fp(0x0C, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fdiv.s.rne", encode_op_fp(0x0C, RS2, RS1, 0, RD),
      setup_f32_add_rounding);
  RUN("fdiv.s.rtz", encode_op_fp(0x0C, RS2, RS1, 1, RD),
      setup_f32_add_rounding);
  RUN("fdiv.s.rdn", encode_op_fp(0x0C, RS2, RS1, 2, RD),
      setup_f32_add_rounding);
  RUN("fdiv.s.rup", encode_op_fp(0x0C, RS2, RS1, 3, RD),
      setup_f32_add_rounding);

  RUN("fsqrt.s", encode_op_fp(0x2C, 0, RS1, 0, RD), setup_f32_sqrt);
  RUN("fsqrt.s.rne", encode_op_fp(0x2C, 0, RS1, 0, RD), setup_f32_add_rounding);
  RUN("fsqrt.s.rtz", encode_op_fp(0x2C, 0, RS1, 1, RD), setup_f32_add_rounding);
  RUN("fsqrt.s.rdn", encode_op_fp(0x2C, 0, RS1, 2, RD), setup_f32_add_rounding);
  RUN("fsqrt.s.rup", encode_op_fp(0x2C, 0, RS1, 3, RD), setup_f32_add_rounding);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Single-precision FMA (rne/rtz/rdn/rup) --\n");
  RUN("fmadd.s", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMADD),
      setup_f32_basic);
  RUN("fmadd.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMADD),
      setup_f32_add_rounding);
  RUN("fmadd.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FMADD),
      setup_f32_add_rounding);
  RUN("fmadd.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FMADD),
      setup_f32_add_rounding);
  RUN("fmadd.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FMADD),
      setup_f32_add_rounding);

  RUN("fmsub.s", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMSUB),
      setup_f32_basic);
  RUN("fmsub.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMSUB),
      setup_f32_add_rounding);
  RUN("fmsub.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FMSUB),
      setup_f32_add_rounding);
  RUN("fmsub.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FMSUB),
      setup_f32_add_rounding);
  RUN("fmsub.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FMSUB),
      setup_f32_add_rounding);

  RUN("fnmadd.s", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMADD),
      setup_f32_basic);
  RUN("fnmadd.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMADD),
      setup_f32_add_rounding);
  RUN("fnmadd.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FNMADD),
      setup_f32_add_rounding);
  RUN("fnmadd.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FNMADD),
      setup_f32_add_rounding);
  RUN("fnmadd.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FNMADD),
      setup_f32_add_rounding);

  RUN("fnmsub.s", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMSUB),
      setup_f32_basic);
  RUN("fnmsub.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMSUB),
      setup_f32_add_rounding);
  RUN("fnmsub.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FNMSUB),
      setup_f32_add_rounding);
  RUN("fnmsub.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FNMSUB),
      setup_f32_add_rounding);
  RUN("fnmsub.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FNMSUB),
      setup_f32_add_rounding);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Single-precision sign / min / max --\n");
  RUN("fsgnj.s", encode_op_fp(0x10, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fsgnjn.s", encode_op_fp(0x10, RS2, RS1, 1, RD), setup_f32_basic);
  RUN("fsgnjx.s", encode_op_fp(0x10, RS2, RS1, 2, RD), setup_f32_basic);
  RUN("fmin.s", encode_op_fp(0x14, RS2, RS1, 0, RD), setup_f32_basic);
  RUN("fmax.s", encode_op_fp(0x14, RS2, RS1, 1, RD), setup_f32_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Single-precision comparison --\n");
  RUN("feq.s", encode_op_fp(0x50, RS2, RS1, 2, RD), setup_f32_basic);
  RUN("flt.s", encode_op_fp(0x50, RS2, RS1, 1, RD), setup_f32_basic);
  RUN("fle.s", encode_op_fp(0x50, RS2, RS1, 0, RD), setup_f32_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Single-precision fclass --\n");
  RUN("fclass.s", encode_op_fp(0x70, 0, RS1, 1, RD), setup_f32_fclass);

  /* ----------------------------------------------------------------------- */
  printf(
      "\n-- Single-precision conversions: float -> int (rne/rtz/rdn/rup) --\n");
  RUN("fcvt.w.s", encode_op_fp(0x60, 0, RS1, 0, RD), setup_f32_to_int);
  RUN("fcvt.w.s.rne", encode_op_fp(0x60, 0, RS1, 0, RD), setup_f32_rounding);
  RUN("fcvt.w.s.rtz", encode_op_fp(0x60, 0, RS1, 1, RD), setup_f32_rounding);
  RUN("fcvt.w.s.rdn", encode_op_fp(0x60, 0, RS1, 2, RD), setup_f32_rounding);
  RUN("fcvt.w.s.rup", encode_op_fp(0x60, 0, RS1, 3, RD), setup_f32_rounding);

  RUN("fcvt.wu.s", encode_op_fp(0x60, 1, RS1, 0, RD), setup_f32_to_int);
  RUN("fcvt.wu.s.rne", encode_op_fp(0x60, 1, RS1, 0, RD), setup_f32_rounding);
  RUN("fcvt.wu.s.rtz", encode_op_fp(0x60, 1, RS1, 1, RD), setup_f32_rounding);
  RUN("fcvt.wu.s.rdn", encode_op_fp(0x60, 1, RS1, 2, RD), setup_f32_rounding);
  RUN("fcvt.wu.s.rup", encode_op_fp(0x60, 1, RS1, 3, RD), setup_f32_rounding);

  RUN("fcvt.l.s", encode_op_fp(0x60, 2, RS1, 0, RD), setup_f32_to_int);
  RUN("fcvt.l.s.rne", encode_op_fp(0x60, 2, RS1, 0, RD), setup_f32_rounding);
  RUN("fcvt.l.s.rtz", encode_op_fp(0x60, 2, RS1, 1, RD), setup_f32_rounding);
  RUN("fcvt.l.s.rdn", encode_op_fp(0x60, 2, RS1, 2, RD), setup_f32_rounding);
  RUN("fcvt.l.s.rup", encode_op_fp(0x60, 2, RS1, 3, RD), setup_f32_rounding);

  RUN("fcvt.lu.s", encode_op_fp(0x60, 3, RS1, 0, RD), setup_f32_to_int);
  RUN("fcvt.lu.s.rne", encode_op_fp(0x60, 3, RS1, 0, RD), setup_f32_rounding);
  RUN("fcvt.lu.s.rtz", encode_op_fp(0x60, 3, RS1, 1, RD), setup_f32_rounding);
  RUN("fcvt.lu.s.rdn", encode_op_fp(0x60, 3, RS1, 2, RD), setup_f32_rounding);
  RUN("fcvt.lu.s.rup", encode_op_fp(0x60, 3, RS1, 3, RD), setup_f32_rounding);

  /* ----------------------------------------------------------------------- */
  printf(
      "\n-- Single-precision conversions: int -> float (rne/rtz/rdn/rup) --\n");
  RUN("fcvt.s.w", encode_op_fp(0x68, 0, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.w.rne", encode_op_fp(0x68, 0, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.w.rtz", encode_op_fp(0x68, 0, RS1, 1, RD), setup_int_regs);
  RUN("fcvt.s.w.rdn", encode_op_fp(0x68, 0, RS1, 2, RD), setup_int_regs);
  RUN("fcvt.s.w.rup", encode_op_fp(0x68, 0, RS1, 3, RD), setup_int_regs);

  RUN("fcvt.s.wu", encode_op_fp(0x68, 1, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.wu.rne", encode_op_fp(0x68, 1, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.wu.rtz", encode_op_fp(0x68, 1, RS1, 1, RD), setup_int_regs);
  RUN("fcvt.s.wu.rdn", encode_op_fp(0x68, 1, RS1, 2, RD), setup_int_regs);
  RUN("fcvt.s.wu.rup", encode_op_fp(0x68, 1, RS1, 3, RD), setup_int_regs);

  RUN("fcvt.s.l", encode_op_fp(0x68, 2, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.l.rne", encode_op_fp(0x68, 2, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.l.rtz", encode_op_fp(0x68, 2, RS1, 1, RD), setup_int_regs);
  RUN("fcvt.s.l.rdn", encode_op_fp(0x68, 2, RS1, 2, RD), setup_int_regs);
  RUN("fcvt.s.l.rup", encode_op_fp(0x68, 2, RS1, 3, RD), setup_int_regs);

  RUN("fcvt.s.lu", encode_op_fp(0x68, 3, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.lu.rne", encode_op_fp(0x68, 3, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.s.lu.rtz", encode_op_fp(0x68, 3, RS1, 1, RD), setup_int_regs);
  RUN("fcvt.s.lu.rdn", encode_op_fp(0x68, 3, RS1, 2, RD), setup_int_regs);
  RUN("fcvt.s.lu.rup", encode_op_fp(0x68, 3, RS1, 3, RD), setup_int_regs);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Cross-precision: f64 -> f32 (rne/rtz/rdn/rup) --\n");
  RUN("fcvt.s.d", encode_op_fp(0x20, 0, RS1, 0, RD), setup_f64_for_s2d);
  RUN("fcvt.s.d.rne", encode_op_fp(0x20, 0, RS1, 0, RD), setup_f64_for_s2d);
  RUN("fcvt.s.d.rtz", encode_op_fp(0x20, 0, RS1, 1, RD), setup_f64_for_s2d);
  RUN("fcvt.s.d.rdn", encode_op_fp(0x20, 0, RS1, 2, RD), setup_f64_for_s2d);
  RUN("fcvt.s.d.rup", encode_op_fp(0x20, 0, RS1, 3, RD), setup_f64_for_s2d);

  RUN("fcvt.d.s", encode_op_fp(0x21, 0, RS1, 0, RD), setup_f32_for_d2s);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Double-precision arithmetic (rne/rtz/rdn/rup) --\n");
  RUN("fadd.d", encode_op_fp(0x01, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fadd.d.rne", encode_op_fp(0x01, RS2, RS1, 0, RD),
      setup_f64_add_rounding);
  RUN("fadd.d.rtz", encode_op_fp(0x01, RS2, RS1, 1, RD),
      setup_f64_add_rounding);
  RUN("fadd.d.rdn", encode_op_fp(0x01, RS2, RS1, 2, RD),
      setup_f64_add_rounding);
  RUN("fadd.d.rup", encode_op_fp(0x01, RS2, RS1, 3, RD),
      setup_f64_add_rounding);

  RUN("fsub.d", encode_op_fp(0x05, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fsub.d.rne", encode_op_fp(0x05, RS2, RS1, 0, RD),
      setup_f64_add_rounding);
  RUN("fsub.d.rtz", encode_op_fp(0x05, RS2, RS1, 1, RD),
      setup_f64_add_rounding);
  RUN("fsub.d.rdn", encode_op_fp(0x05, RS2, RS1, 2, RD),
      setup_f64_add_rounding);
  RUN("fsub.d.rup", encode_op_fp(0x05, RS2, RS1, 3, RD),
      setup_f64_add_rounding);

  RUN("fmul.d", encode_op_fp(0x09, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fmul.d.rne", encode_op_fp(0x09, RS2, RS1, 0, RD),
      setup_f64_add_rounding);
  RUN("fmul.d.rtz", encode_op_fp(0x09, RS2, RS1, 1, RD),
      setup_f64_add_rounding);
  RUN("fmul.d.rdn", encode_op_fp(0x09, RS2, RS1, 2, RD),
      setup_f64_add_rounding);
  RUN("fmul.d.rup", encode_op_fp(0x09, RS2, RS1, 3, RD),
      setup_f64_add_rounding);

  RUN("fdiv.d", encode_op_fp(0x0D, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fdiv.d.rne", encode_op_fp(0x0D, RS2, RS1, 0, RD),
      setup_f64_add_rounding);
  RUN("fdiv.d.rtz", encode_op_fp(0x0D, RS2, RS1, 1, RD),
      setup_f64_add_rounding);
  RUN("fdiv.d.rdn", encode_op_fp(0x0D, RS2, RS1, 2, RD),
      setup_f64_add_rounding);
  RUN("fdiv.d.rup", encode_op_fp(0x0D, RS2, RS1, 3, RD),
      setup_f64_add_rounding);

  RUN("fsqrt.d", encode_op_fp(0x2D, 0, RS1, 0, RD), setup_f64_sqrt);
  RUN("fsqrt.d.rne", encode_op_fp(0x2D, 0, RS1, 0, RD), setup_f64_add_rounding);
  RUN("fsqrt.d.rtz", encode_op_fp(0x2D, 0, RS1, 1, RD), setup_f64_add_rounding);
  RUN("fsqrt.d.rdn", encode_op_fp(0x2D, 0, RS1, 2, RD), setup_f64_add_rounding);
  RUN("fsqrt.d.rup", encode_op_fp(0x2D, 0, RS1, 3, RD), setup_f64_add_rounding);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Double-precision FMA (rne/rtz/rdn/rup) --\n");
  RUN("fmadd.d", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMADD),
      setup_f64_basic);
  RUN("fmadd.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMADD),
      setup_f64_add_rounding);
  RUN("fmadd.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FMADD),
      setup_f64_add_rounding);
  RUN("fmadd.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FMADD),
      setup_f64_add_rounding);
  RUN("fmadd.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FMADD),
      setup_f64_add_rounding);

  RUN("fmsub.d", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMSUB),
      setup_f64_basic);
  RUN("fmsub.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMSUB),
      setup_f64_add_rounding);
  RUN("fmsub.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FMSUB),
      setup_f64_add_rounding);
  RUN("fmsub.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FMSUB),
      setup_f64_add_rounding);
  RUN("fmsub.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FMSUB),
      setup_f64_add_rounding);

  RUN("fnmadd.d", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMADD),
      setup_f64_basic);
  RUN("fnmadd.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMADD),
      setup_f64_add_rounding);
  RUN("fnmadd.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FNMADD),
      setup_f64_add_rounding);
  RUN("fnmadd.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FNMADD),
      setup_f64_add_rounding);
  RUN("fnmadd.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FNMADD),
      setup_f64_add_rounding);

  RUN("fnmsub.d", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMSUB),
      setup_f64_basic);
  RUN("fnmsub.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMSUB),
      setup_f64_add_rounding);
  RUN("fnmsub.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FNMSUB),
      setup_f64_add_rounding);
  RUN("fnmsub.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FNMSUB),
      setup_f64_add_rounding);
  RUN("fnmsub.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FNMSUB),
      setup_f64_add_rounding);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Double-precision min / max --\n");
  RUN("fmin.d", encode_op_fp(0x15, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fmax.d", encode_op_fp(0x15, RS2, RS1, 1, RD), setup_f64_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Double-precision comparison --\n");
  RUN("feq.d", encode_op_fp(0x51, RS2, RS1, 2, RD), setup_f64_basic);
  RUN("flt.d", encode_op_fp(0x51, RS2, RS1, 1, RD), setup_f64_basic);
  RUN("fle.d", encode_op_fp(0x51, RS2, RS1, 0, RD), setup_f64_basic);

  /* ----------------------------------------------------------------------- */
  printf(
      "\n-- Double-precision conversions: float -> int (rne/rtz/rdn/rup) --\n");
  RUN("fcvt.w.d", encode_op_fp(0x61, 0, RS1, 0, RD), setup_f64_to_int);
  RUN("fcvt.w.d.rne", encode_op_fp(0x61, 0, RS1, 0, RD), setup_f64_rounding);
  RUN("fcvt.w.d.rtz", encode_op_fp(0x61, 0, RS1, 1, RD), setup_f64_rounding);
  RUN("fcvt.w.d.rdn", encode_op_fp(0x61, 0, RS1, 2, RD), setup_f64_rounding);
  RUN("fcvt.w.d.rup", encode_op_fp(0x61, 0, RS1, 3, RD), setup_f64_rounding);

  RUN("fcvt.wu.d", encode_op_fp(0x61, 1, RS1, 0, RD), setup_f64_to_int);
  RUN("fcvt.wu.d.rne", encode_op_fp(0x61, 1, RS1, 0, RD), setup_f64_rounding);
  RUN("fcvt.wu.d.rtz", encode_op_fp(0x61, 1, RS1, 1, RD), setup_f64_rounding);
  RUN("fcvt.wu.d.rdn", encode_op_fp(0x61, 1, RS1, 2, RD), setup_f64_rounding);
  RUN("fcvt.wu.d.rup", encode_op_fp(0x61, 1, RS1, 3, RD), setup_f64_rounding);

  RUN("fcvt.l.d", encode_op_fp(0x61, 2, RS1, 0, RD), setup_f64_to_int);
  RUN("fcvt.l.d.rne", encode_op_fp(0x61, 2, RS1, 0, RD), setup_f64_rounding);
  RUN("fcvt.l.d.rtz", encode_op_fp(0x61, 2, RS1, 1, RD), setup_f64_rounding);
  RUN("fcvt.l.d.rdn", encode_op_fp(0x61, 2, RS1, 2, RD), setup_f64_rounding);
  RUN("fcvt.l.d.rup", encode_op_fp(0x61, 2, RS1, 3, RD), setup_f64_rounding);

  RUN("fcvt.lu.d", encode_op_fp(0x61, 3, RS1, 0, RD), setup_f64_to_int);
  RUN("fcvt.lu.d.rne", encode_op_fp(0x61, 3, RS1, 0, RD), setup_f64_rounding);
  RUN("fcvt.lu.d.rtz", encode_op_fp(0x61, 3, RS1, 1, RD), setup_f64_rounding);
  RUN("fcvt.lu.d.rdn", encode_op_fp(0x61, 3, RS1, 2, RD), setup_f64_rounding);
  RUN("fcvt.lu.d.rup", encode_op_fp(0x61, 3, RS1, 3, RD), setup_f64_rounding);

  /* ----------------------------------------------------------------------- */
  printf(
      "\n-- Double-precision conversions: int -> float (rne/rtz/rdn/rup) --\n");
  RUN("fcvt.d.w", encode_op_fp(0x69, 0, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.d.wu", encode_op_fp(0x69, 1, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.d.l", encode_op_fp(0x69, 2, RS1, 0, RD), setup_int_regs);
  RUN("fcvt.d.lu", encode_op_fp(0x69, 3, RS1, 0, RD), setup_int_regs);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Cross-precision: f32 -> f64 --\n");
  RUN("fcvt.d.s", encode_op_fp(0x21, 0, RS1, 0, RD), setup_f32_for_d2s);

#undef RUN

  printf("\n=== Results: %d / %d passed ===\n", passed, total);
  return (passed == total) ? EXIT_SUCCESS : EXIT_FAILURE;
}
