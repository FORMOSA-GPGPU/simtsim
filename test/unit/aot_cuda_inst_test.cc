/*
 * AOT CUDA instruction translation unit test.
 *
 * For each instruction:
 *   - Build an AOT CUDA dispatch device function via AOTCUDABuilder
 *   - Wrap it in a PTX kernel that dispatches per GPU thread
 *   - Emit PTX via dump_asm() and load via CUDA Driver API
 *   - Compare results against the CPU software reference (exec_table)
 */

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "decode.h"
#include "execute.h"
#include "if_mem.h"
#include "instr.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "riscv_aot_cuda.h"
#include "simt.h"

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

static constexpr uint64_t F64_POS_INF = 0x7FF0000000000000ULL;
static constexpr uint64_t F64_QNAN = 0x7FF8000000000000ULL;
static constexpr uint64_t F64_POS_ZERO = 0x0000000000000000ULL;

/* =========================================================================
 * Warp setup functions
 * ========================================================================= */

using SetupFn = void (*)(Warp &);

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
  w.gpr(0, 1) = F32(1.0f);
  w.gpr(1, 1) = F32_POS_INF;
  w.gpr(2, 1) = F32_QNAN;
  w.gpr(3, 1) = F32_POS_ZERO;
}

static void setup_f64_fclass(Warp &w) {
  w.gpr(0, 1) = F64(1.0);
  w.gpr(1, 1) = F64_POS_INF;
  w.gpr(2, 1) = F64_QNAN;
  w.gpr(3, 1) = F64_POS_ZERO;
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
  w.gpr(0, 1) = 0x111;
  w.gpr(0, 2) = 0;
  w.gpr(1, 1) = 0x222;
  w.gpr(1, 2) = 1;
  w.gpr(2, 1) = 0x333;
  w.gpr(2, 2) = 0;
  w.gpr(3, 1) = 0x444;
  w.gpr(3, 2) = 0x555;
}

static void setup_amo(Warp &w) {
  w.gpr(0, 1) = 0;
  w.gpr(0, 2) = 0x10;
  w.gpr(1, 1) = 8;
  w.gpr(1, 2) = 0x20;
  w.gpr(2, 1) = 16;
  w.gpr(2, 2) = 0x30;
  w.gpr(3, 1) = 24;
  w.gpr(3, 2) = 0x40;
}

/* =========================================================================
 * Warp initialisation
 * ========================================================================= */

static BackedMem g_backed_mem;

static void init_warp(Warp &w, SetupFn setup) {
  w.set_dmem_if(&g_backed_mem);
  w.dmi() = g_backed_mem.buf_;
  w.amask().fill(1);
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
 * AOT CUDA instruction dispatch switch
 * ========================================================================= */

static bool aot_cuda_build_instr(cuda::AOTCUDABuilder &aot,
                                 llvm::Function *func, const RVInstr &instr) {
  switch (instr.type()) {
    /* integer arithmetic */
    case ADD:
      aot.build_add(func, instr);
      return true;
    case SUB:
      aot.build_sub(func, instr);
      return true;
    case SLL:
      aot.build_sll(func, instr);
      return true;
    case SLT:
      aot.build_slt(func, instr);
      return true;
    case SLTU:
      aot.build_sltu(func, instr);
      return true;
    case XOR:
      aot.build_xor(func, instr);
      return true;
    case SRL:
      aot.build_srl(func, instr);
      return true;
    case SRA:
      aot.build_sra(func, instr);
      return true;
    case OR:
      aot.build_or(func, instr);
      return true;
    case AND:
      aot.build_and(func, instr);
      return true;
    case ADDI:
      aot.build_addi(func, instr);
      return true;
    case SLTI:
      aot.build_slti(func, instr);
      return true;
    case SLTIU:
      aot.build_sltiu(func, instr);
      return true;
    case XORI:
      aot.build_xori(func, instr);
      return true;
    case ORI:
      aot.build_ori(func, instr);
      return true;
    case ANDI:
      aot.build_andi(func, instr);
      return true;
    case SLLI:
      aot.build_slli(func, instr);
      return true;
    case SRLI:
      aot.build_srli(func, instr);
      return true;
    case SRAI:
      aot.build_srai(func, instr);
      return true;
    /* integer 32-bit */
    case ADDW:
      aot.build_addw(func, instr);
      return true;
    case SUBW:
      aot.build_subw(func, instr);
      return true;
    case SLLW:
      aot.build_sllw(func, instr);
      return true;
    case SRLW:
      aot.build_srlw(func, instr);
      return true;
    case SRAW:
      aot.build_sraw(func, instr);
      return true;
    case ADDIW:
      aot.build_addiw(func, instr);
      return true;
    case SLLIW:
      aot.build_slliw(func, instr);
      return true;
    case SRLIW:
      aot.build_srliw(func, instr);
      return true;
    case SRAIW:
      aot.build_sraiw(func, instr);
      return true;
    /* multiply / divide */
    case MUL:
      aot.build_mul(func, instr);
      return true;
    case MULH:
      aot.build_mulh(func, instr);
      return true;
    case MULHSU:
      aot.build_mulhsu(func, instr);
      return true;
    case MULHU:
      aot.build_mulhu(func, instr);
      return true;
    case DIV:
      aot.build_div(func, instr);
      return true;
    case DIVU:
      aot.build_divu(func, instr);
      return true;
    case REM:
      aot.build_rem(func, instr);
      return true;
    case REMU:
      aot.build_remu(func, instr);
      return true;
    /* multiply / divide 32-bit */
    case MULW:
      aot.build_mulw(func, instr);
      return true;
    case DIVW:
      aot.build_divw(func, instr);
      return true;
    case DIVUW:
      aot.build_divuw(func, instr);
      return true;
    case REMW:
      aot.build_remw(func, instr);
      return true;
    case REMUW:
      aot.build_remuw(func, instr);
      return true;
    /* Zicond extension */
    case CZERO_EQZ:
      aot.build_czero_eqz(func, instr);
      return true;
    case CZERO_NEQ:
      aot.build_czero_neq(func, instr);
      return true;
    /* atomic */
    case AMOSWAP_W:
      aot.build_amoswap_w(func, instr);
      return true;
    case AMOADD_W:
      aot.build_amoadd_w(func, instr);
      return true;
    case AMOXOR_W:
      aot.build_amoxor_w(func, instr);
      return true;
    case AMOAND_W:
      aot.build_amoand_w(func, instr);
      return true;
    case AMOOR_W:
      aot.build_amoor_w(func, instr);
      return true;
    case AMOMIN_W:
      aot.build_amomin_w(func, instr);
      return true;
    case AMOMAX_W:
      aot.build_amomax_w(func, instr);
      return true;
    case AMOMINU_W:
      aot.build_amominu_w(func, instr);
      return true;
    case AMOMAXU_W:
      aot.build_amomaxu_w(func, instr);
      return true;
    case AMOSWAP_D:
      aot.build_amoswap_d(func, instr);
      return true;
    case AMOADD_D:
      aot.build_amoadd_d(func, instr);
      return true;
    case AMOXOR_D:
      aot.build_amoxor_d(func, instr);
      return true;
    case AMOAND_D:
      aot.build_amoand_d(func, instr);
      return true;
    case AMOOR_D:
      aot.build_amoor_d(func, instr);
      return true;
    case AMOMIN_D:
      aot.build_amomin_d(func, instr);
      return true;
    case AMOMAX_D:
      aot.build_amomax_d(func, instr);
      return true;
    case AMOMINU_D:
      aot.build_amominu_d(func, instr);
      return true;
    case AMOMAXU_D:
      aot.build_amomaxu_d(func, instr);
      return true;
    /* single-precision */
    case FADD_S:
      aot.build_fadd_s(func, instr);
      return true;
    case FSUB_S:
      aot.build_fsub_s(func, instr);
      return true;
    case FMUL_S:
      aot.build_fmul_s(func, instr);
      return true;
    case FDIV_S:
      aot.build_fdiv_s(func, instr);
      return true;
    case FSQRT_S:
      aot.build_fsqrt_s(func, instr);
      return true;
    case FMADD_S:
      aot.build_fmadd_s(func, instr);
      return true;
    case FMSUB_S:
      aot.build_fmsub_s(func, instr);
      return true;
    case FNMADD_S:
      aot.build_fnmadd_s(func, instr);
      return true;
    case FNMSUB_S:
      aot.build_fnmsub_s(func, instr);
      return true;
    case FSGNJ_S:
      aot.build_fsgnj_s(func, instr);
      return true;
    case FSGNJN_S:
      aot.build_fsgnjn_s(func, instr);
      return true;
    case FSGNJX_S:
      aot.build_fsgnjx_s(func, instr);
      return true;
    case FMIN_S:
      aot.build_fmin_s(func, instr);
      return true;
    case FMAX_S:
      aot.build_fmax_s(func, instr);
      return true;
    case FEQ_S:
      aot.build_feq_s(func, instr);
      return true;
    case FLT_S:
      aot.build_flt_s(func, instr);
      return true;
    case FLE_S:
      aot.build_fle_s(func, instr);
      return true;
    case FCLASS_S:
      aot.build_fclass_s(func, instr);
      return true;
    case FCVT_W_S:
      aot.build_fcvt_w_s(func, instr);
      return true;
    case FCVT_WU_S:
      aot.build_fcvt_wu_s(func, instr);
      return true;
    case FCVT_L_S:
      aot.build_fcvt_l_s(func, instr);
      return true;
    case FCVT_LU_S:
      aot.build_fcvt_lu_s(func, instr);
      return true;
    case FCVT_S_W:
      aot.build_fcvt_s_w(func, instr);
      return true;
    case FCVT_S_WU:
      aot.build_fcvt_s_wu(func, instr);
      return true;
    case FCVT_S_L:
      aot.build_fcvt_s_l(func, instr);
      return true;
    case FCVT_S_LU:
      aot.build_fcvt_s_lu(func, instr);
      return true;
    case FCVT_S_D:
      aot.build_fcvt_s_d(func, instr);
      return true;
    /* double-precision */
    case FADD_D:
      aot.build_fadd_d(func, instr);
      return true;
    case FSUB_D:
      aot.build_fsub_d(func, instr);
      return true;
    case FMUL_D:
      aot.build_fmul_d(func, instr);
      return true;
    case FDIV_D:
      aot.build_fdiv_d(func, instr);
      return true;
    case FSQRT_D:
      aot.build_fsqrt_d(func, instr);
      return true;
    case FMADD_D:
      aot.build_fmadd_d(func, instr);
      return true;
    case FMSUB_D:
      aot.build_fmsub_d(func, instr);
      return true;
    case FNMADD_D:
      aot.build_fnmadd_d(func, instr);
      return true;
    case FNMSUB_D:
      aot.build_fnmsub_d(func, instr);
      return true;
    case FSGNJ_D:
      aot.build_fsgnj_d(func, instr);
      return true;
    case FSGNJN_D:
      aot.build_fsgnjn_d(func, instr);
      return true;
    case FSGNJX_D:
      aot.build_fsgnjx_d(func, instr);
      return true;
    case FMIN_D:
      aot.build_fmin_d(func, instr);
      return true;
    case FMAX_D:
      aot.build_fmax_d(func, instr);
      return true;
    case FEQ_D:
      aot.build_feq_d(func, instr);
      return true;
    case FLT_D:
      aot.build_flt_d(func, instr);
      return true;
    case FLE_D:
      aot.build_fle_d(func, instr);
      return true;
    case FCLASS_D:
      aot.build_fclass_d(func, instr);
      return true;
    case FCVT_W_D:
      aot.build_fcvt_w_d(func, instr);
      return true;
    case FCVT_WU_D:
      aot.build_fcvt_wu_d(func, instr);
      return true;
    case FCVT_L_D:
      aot.build_fcvt_l_d(func, instr);
      return true;
    case FCVT_LU_D:
      aot.build_fcvt_lu_d(func, instr);
      return true;
    case FCVT_D_W:
      aot.build_fcvt_d_w(func, instr);
      return true;
    case FCVT_D_WU:
      aot.build_fcvt_d_wu(func, instr);
      return true;
    case FCVT_D_L:
      aot.build_fcvt_d_l(func, instr);
      return true;
    case FCVT_D_LU:
      aot.build_fcvt_d_lu(func, instr);
      return true;
    case FCVT_D_S:
      aot.build_fcvt_d_s(func, instr);
      return true;
    case LUI:
      aot.build_lui(func, instr);
      return true;
    case AUIPC:
      aot.build_auipc(func, instr);
      return true;
    default:
      return false;
  }
}

/* =========================================================================
 * PTX kernel wrapper construction
 *
 * Adds a PTX kernel to the AOTCUDABuilder's module:
 *   void kernel_name(uint64_t* gpr_buf) {
 *     int tid = threadIdx.x;
 *     dispatch(0, &gpr_buf[tid * 33], tid, 0);
 *   }
 *
 * Per-thread gpr_buf layout (33 x uint64_t):
 *   [0..31] : initial / result GPR values
 *   [32]    : result PC
 * ========================================================================= */

static void add_wrapper_kernel(cuda::AOTCUDABuilder &aot,
                               const std::string &kernel_name) {
  llvm::LLVMContext &ctx = aot.llvm_context();
  llvm::Module &mod = aot.llvm_module();

  llvm::Type *voidt = llvm::Type::getVoidTy(ctx);
  llvm::Type *i64t = llvm::Type::getInt64Ty(ctx);
  llvm::Type *ptrt = llvm::PointerType::getUnqual(ctx);

  /* void kernel(ptr gpr_buf, i64 mscratch, ptr mem_base) */
  llvm::FunctionType *kernel_type =
      llvm::FunctionType::get(voidt, {ptrt, i64t, ptrt}, false);
  llvm::Function *kernel = llvm::Function::Create(
      kernel_type, llvm::Function::ExternalLinkage, kernel_name, mod);
  kernel->setCallingConv(llvm::CallingConv::PTX_Kernel);
  kernel->getArg(0)->setName("gpr_buf");
  kernel->getArg(1)->setName("mscratch");
  kernel->getArg(2)->setName("mem_base");

  llvm::BasicBlock *entry = llvm::BasicBlock::Create(ctx, "entry", kernel);
  llvm::IRBuilder<> builder(ctx);
  builder.SetInsertPoint(entry);

  /* tid = threadIdx.x */
  llvm::Function *tid_intr = llvm::Intrinsic::getOrInsertDeclaration(
      &mod, llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x);
  llvm::Value *tid_i32 = builder.CreateCall(tid_intr, {}, "tid.i32");
  llvm::Value *tid = builder.CreateZExt(tid_i32, i64t, "tid");

  /* thread_ptr = &gpr_buf[tid * 33] */
  llvm::Value *stride = llvm::ConstantInt::get(i64t, 33);
  llvm::Value *thread_offset = builder.CreateMul(tid, stride, "thread.offset");
  llvm::Value *thread_ptr =
      builder.CreateGEP(i64t, kernel->getArg(0), thread_offset, "thread_ptr");

  /* call dispatch(pc=0, mem_base=mem_base, mhartid=tid, mscratch=thread_ptr) */
  llvm::Function *dispatch = mod.getFunction("dispatch");
  llvm::Value *thread_ptr_int = builder.CreatePtrToInt(thread_ptr, i64t);
  builder.CreateCall(dispatch, {llvm::ConstantInt::get(i64t, 0),
                                kernel->getArg(2), tid, thread_ptr_int});
  builder.CreateRetVoid();
}

/* =========================================================================
 * CUDA Driver API error check helper
 * ========================================================================= */

#define CHECK_CU(call)                                                        \
  do {                                                                        \
    CUresult _err = (call);                                                   \
    if (_err != CUDA_SUCCESS) {                                               \
      const char *_msg;                                                       \
      cuGetErrorString(_err, &_msg);                                          \
      fprintf(stderr, "CUDA Driver error at %s:%d: %s\n", __FILE__, __LINE__, \
              _msg);                                                          \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

/* =========================================================================
 * NaN detection (accepts both f32 and f64 bit patterns)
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

/* =========================================================================
 * Test runner
 * ========================================================================= */

static CUdevice g_device;
static CUcontext g_context;

static int run_test(const char *name, uint32_t word, SetupFn setup) {
  /* separate backing stores so CUDA and scalar paths do not share memory */
  BackedMem ref_mem;
  BackedMem aot_mem;

  /* CPU reference */
  Warp ref_warp(nullptr);
  init_warp(ref_warp, setup);
  ref_warp.set_dmem_if(&ref_mem);

  RVInstr ref_instr;
  decode(&ref_instr, word);
  exec_table[static_cast<int>(ref_instr.type())](ref_warp, ref_instr);

  /* Build snapshot warp for initial register values */
  Warp snap_warp(nullptr);
  init_warp(snap_warp, setup);

  /* Build AOT CUDA PTX for the instruction */
  cuda::AOTCUDABuilder aot;
  llvm::Function *dispatch_func = aot.build_dispatch_func();

  /* Workaround: Remove default GPR/PC initializers from dispatch_func */
  {
    std::vector<llvm::Instruction *> to_delete;
    for (auto &inst : dispatch_func->getEntryBlock()) {
      if (llvm::isa<llvm::StoreInst>(&inst)) {
        to_delete.push_back(&inst);
      }
    }
    for (auto *inst : to_delete) inst->eraseFromParent();
  }

  aot.set_insert_point(&dispatch_func->getEntryBlock());

  /* Inject GPR pre-loads: read initial values from thread_ptr (mscratch arg)
   * into GPR allocas before the instruction executes */
  {
    llvm::LLVMContext &llvm_ctx = aot.llvm_context();
    llvm::Type *i64t = llvm::Type::getInt64Ty(llvm_ctx);
    llvm::Type *ptrt = llvm::PointerType::getUnqual(llvm_ctx);
    llvm::IRBuilder<> b(llvm_ctx);
    b.SetInsertPoint(&dispatch_func->getEntryBlock());
    llvm::Value *thread_ptr_int = dispatch_func->getArg(3);
    llvm::Value *thread_ptr = b.CreateIntToPtr(thread_ptr_int, ptrt);
    for (int r = 1; r < 32; ++r) {
      llvm::Value *gep = b.CreateGEP(i64t, thread_ptr, b.getInt64(r));
      llvm::Value *val = b.CreateLoad(i64t, gep);
      aot.build_gpr_write(r, val);
    }
    /* Pre-load PC */
    {
      llvm::Value *gep = b.CreateGEP(i64t, thread_ptr, b.getInt64(32));
      llvm::Value *val = b.CreateLoad(i64t, gep);
      aot.build_pc_write(val);
    }
  }

  RVInstr aot_instr;
  decode(&aot_instr, word);

  auto res = aot_cuda_build_instr(aot, dispatch_func, aot_instr);
  if (!res) {
    fprintf(stderr, "  SKIP %s (instruction not implemented in AOT CUDA)\n",
            name);
    return 0;
  }

  /* Flush GPRs and PC back to thread_ptr (mscratch arg), then terminate */
  {
    llvm::LLVMContext &llvm_ctx = aot.llvm_context();
    llvm::Type *i64t = llvm::Type::getInt64Ty(llvm_ctx);
    llvm::Type *ptrt = llvm::PointerType::getUnqual(llvm_ctx);
    llvm::IRBuilder<> b(llvm_ctx);
    b.SetInsertPoint(&dispatch_func->getEntryBlock());
    llvm::Value *thread_ptr_int = dispatch_func->getArg(3);
    llvm::Value *thread_ptr = b.CreateIntToPtr(thread_ptr_int, ptrt);
    for (int r = 0; r < 32; ++r) {
      llvm::Value *val = aot.build_gpr_read(r);
      llvm::Value *gep = b.CreateGEP(i64t, thread_ptr, b.getInt64(r));
      b.CreateStore(val, gep);
    }
    llvm::Value *pc_val = aot.build_pc_read();
    llvm::Value *pc_gep = b.CreateGEP(i64t, thread_ptr, b.getInt64(32));
    b.CreateStore(pc_val, pc_gep);
    b.CreateRetVoid();
  }

  /* Add PTX kernel wrapper that calls dispatch for each GPU thread.
   * Replace dots with underscores to form a valid PTX identifier. */
  std::string kernel_name = std::string("aot_test_") + name;
  for (char &c : kernel_name) {
    if (c == '.') {
      c = '_';
    }
  }
  add_wrapper_kernel(aot, kernel_name);

  aot.verify_module();
  aot.optimize_module();
  aot.verify_module();

  std::string ptx = aot.dump_asm();

  /* Load PTX via CUDA Driver API */
  CUmodule cu_mod;
  CHECK_CU(cuModuleLoadData(&cu_mod, ptx.c_str()));

  CUfunction cu_kernel;
  CHECK_CU(cuModuleGetFunction(&cu_kernel, cu_mod, kernel_name.c_str()));

  /* Build per-thread GPR input buffer from snapshot warp.
   * Layout per thread: [0..31] = initial GPRs, [32] = PC output */
  uint64_t h_buf[NUM_THREADS][33] = {};
  for (int t = 0; t < NUM_THREADS; t++) {
    for (int r = 0; r < 32; r++) {
      h_buf[t][r] = snap_warp.gpr(t, r);
    }
  }

  CUdeviceptr d_buf, d_mem;
  CHECK_CU(cuMemAlloc(&d_buf, sizeof(h_buf)));
  CHECK_CU(cuMemcpyHtoD(d_buf, h_buf, sizeof(h_buf)));

  CHECK_CU(cuMemAlloc(&d_mem, BackedMem::SIZE));
  CHECK_CU(cuMemcpyHtoD(d_mem, aot_mem.buf_, BackedMem::SIZE));

  uint64_t mscratch_val = 0;
  void *args[] = {&d_buf, &mscratch_val, &d_mem};
  CHECK_CU(cuLaunchKernel(cu_kernel, 1, 1, 1, NUM_THREADS, 1, 1, 0, nullptr,
                          args, nullptr));
  CHECK_CU(cuCtxSynchronize());
  CHECK_CU(cuMemcpyDtoH(h_buf, d_buf, sizeof(h_buf)));
  CHECK_CU(cuMemcpyDtoH(aot_mem.buf_, d_mem, BackedMem::SIZE));
  CHECK_CU(cuMemFree(d_buf));
  CHECK_CU(cuMemFree(d_mem));
  CHECK_CU(cuModuleUnload(cu_mod));

  /* Compare results against CPU reference */
  int failures = 0;
  for (int t = 0; t < NUM_THREADS; t++) {
    uint64_t ref_val = ref_warp.gpr(t, RD);
    uint64_t got_val = h_buf[t][RD];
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
    if (h_buf[t][32] != 4) {
      printf("  FAIL %s[t%d]: pc=%llu expected 4\n", name, t,
             (unsigned long long)h_buf[t][32]);
      failures++;
    }
  }

  /* compare backing memory (catches store/atomic correctness) */
  for (size_t b = 0; b < BackedMem::SIZE; b++) {
    if (aot_mem.buf_[b] != ref_mem.buf_[b]) {
      printf(
          "  FAIL %s: memory mismatch at byte 0x%zx (got=0x%02x ref=0x%02x)\n",
          name, b, aot_mem.buf_[b], ref_mem.buf_[b]);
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
  CHECK_CU(cuInit(0));
  CHECK_CU(cuDeviceGet(&g_device, 0));
  CHECK_CU(cuCtxCreate(&g_context, 0, g_device));

  int total = 0;
  int passed = 0;

#define RUN(name, word, setup)              \
  do {                                      \
    total++;                                \
    if (run_test(name, word, setup) == 0) { \
      passed++;                             \
    }                                       \
  } while (0)

  printf("=== AOT CUDA instruction unit tests ===\n");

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
  printf("\n-- Double-precision sign / min / max --\n");
  RUN("fsgnj.d", encode_op_fp(0x11, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fsgnjn.d", encode_op_fp(0x11, RS2, RS1, 1, RD), setup_f64_basic);
  RUN("fsgnjx.d", encode_op_fp(0x11, RS2, RS1, 2, RD), setup_f64_basic);
  RUN("fmin.d", encode_op_fp(0x15, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fmax.d", encode_op_fp(0x15, RS2, RS1, 1, RD), setup_f64_basic);

  /* ----------------------------------------------------------------------- */
  printf("\n-- Double-precision comparison --\n");
  RUN("feq.d", encode_op_fp(0x51, RS2, RS1, 2, RD), setup_f64_basic);
  RUN("flt.d", encode_op_fp(0x51, RS2, RS1, 1, RD), setup_f64_basic);
  RUN("fle.d", encode_op_fp(0x51, RS2, RS1, 0, RD), setup_f64_basic);
  RUN("fclass.d", encode_op_fp(0x71, 0, RS1, 1, RD), setup_f64_fclass);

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
  printf("\n-- U-type instructions --\n");
  RUN("lui", (uint32_t(0x12345) << 12) | (uint32_t(RD) << 7) | 0x37u,
      setup_int_basic);
  RUN("auipc", (uint32_t(0x12345) << 12) | (uint32_t(RD) << 7) | 0x17u,
      setup_int_basic);

#undef RUN

  printf("\n=== Results: %d / %d passed ===\n", passed, total);

  CHECK_CU(cuCtxDestroy(g_context));
  return (passed == total) ? EXIT_SUCCESS : EXIT_FAILURE;
}
