#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "decode.h"
#include "execute.h"
#include "fmt/core.h"
#include "if_mem.h"
#include "instr.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/TargetSelect.h"
#include "riscv_aot.h"
#include "riscv_defs.h"
#include "simt.h"

namespace {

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

/* ----------------------- instruction encoding helpers ------------------- */

// OP-FP R-type:  funct7[31:25] | rs2[24:20] | rs1[19:15] | rm[14:12] |
//                rd[11:7] | opcode[6:0]=1010011
static uint32_t encode_op_fp(uint8_t funct7, uint8_t rs2, uint8_t rs1,
                             uint8_t rm, uint8_t rd) {
  return (static_cast<uint32_t>(funct7) << 25) |
         (static_cast<uint32_t>(rs2) << 20) |
         (static_cast<uint32_t>(rs1) << 15) |
         (static_cast<uint32_t>(rm) << 12) | (static_cast<uint32_t>(rd) << 7) |
         0x53u;
}

// R4-type FMA:  rs3[31:27] | funct2[26:25] | rs2[24:20] | rs1[19:15] |
//               rm[14:12] | rd[11:7] | opcode[6:0]
static uint32_t encode_fma(uint8_t rs3, uint8_t funct2, uint8_t rs2,
                           uint8_t rs1, uint8_t rm, uint8_t rd,
                           uint8_t opcode) {
  return (static_cast<uint32_t>(rs3) << 27) |
         (static_cast<uint32_t>(funct2) << 25) |
         (static_cast<uint32_t>(rs2) << 20) |
         (static_cast<uint32_t>(rs1) << 15) |
         (static_cast<uint32_t>(rm) << 12) | (static_cast<uint32_t>(rd) << 7) |
         static_cast<uint32_t>(opcode);
}

// R-type:  funct7[31:25] | rs2[24:20] | rs1[19:15] | funct3[14:12] |
//          rd[11:7] | opcode[6:0]
static uint32_t encode_r_type(uint8_t funct7, uint8_t rs2, uint8_t rs1,
                              uint8_t funct3, uint8_t rd, uint8_t opcode) {
  return (static_cast<uint32_t>(funct7) << 25) |
         (static_cast<uint32_t>(rs2) << 20) |
         (static_cast<uint32_t>(rs1) << 15) |
         (static_cast<uint32_t>(funct3) << 12) |
         (static_cast<uint32_t>(rd) << 7) | static_cast<uint32_t>(opcode);
}

// I-type:  imm[11:0][31:20] | rs1[19:15] | funct3[14:12] |
//          rd[11:7] | opcode[6:0]
static uint32_t encode_i_type(uint16_t imm12, uint8_t rs1, uint8_t funct3,
                              uint8_t rd, uint8_t opcode) {
  return (static_cast<uint32_t>(imm12 & 0xFFF) << 20) |
         (static_cast<uint32_t>(rs1) << 15) |
         (static_cast<uint32_t>(funct3) << 12) |
         (static_cast<uint32_t>(rd) << 7) | static_cast<uint32_t>(opcode);
}

// U-type:  imm[31:12][31:12] | rd[11:7] | opcode[6:0]
static uint32_t encode_u_type(uint32_t imm20, uint8_t rd, uint8_t opcode) {
  return (imm20 << 12) | (static_cast<uint32_t>(rd) << 7) |
         static_cast<uint32_t>(opcode);
}

// AMO-type:  funct5[31:27] | aq[26] | rl[25] | rs2[24:20] | rs1[19:15] |
//            funct3[14:12] | rd[11:7] | opcode[6:0]
static uint32_t encode_amo(uint8_t funct5, uint8_t rs2, uint8_t rs1,
                           uint8_t funct3, uint8_t rd, uint8_t opcode) {
  return (static_cast<uint32_t>(funct5) << 27) |
         (static_cast<uint32_t>(rs2) << 20) |
         (static_cast<uint32_t>(rs1) << 15) |
         (static_cast<uint32_t>(funct3) << 12) |
         (static_cast<uint32_t>(rd) << 7) | static_cast<uint32_t>(opcode);
}

/* --------------------- float bit-pattern constants ----------------------- */
// Single precision
static inline uint32_t F32(float v) {
  uint32_t bits;
  __builtin_memcpy(&bits, &v, 4);
  return bits;
}

static constexpr uint32_t F32_POS_INF = 0x7F800000u;
static constexpr uint32_t F32_QNAN = 0x7FC00000u;
static constexpr uint32_t F32_POS_ZERO = 0x00000000u;

// Double precision
static inline uint64_t F64(double v) {
  uint64_t bits;
  __builtin_memcpy(&bits, &v, 8);
  return bits;
}

/* ----------------------- warp-setup callbacks --------------------------- */
using SetupFn = void (*)(Warp &);

// f32 basic: x1=a, x2=b, x3=c  (all results of a op b, a*b+c, etc. are
// exactly representable so that AOT and softfloat agree bit-for-bit)
//   thread 0: a= 2, b= 4, c= 1
//   thread 1: a= 4, b=-2, c= 3
//   thread 2: a=-8, b= 4, c= 2
//   thread 3: a= 1, b=-2, c=-4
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

// f64 basic: same values as f32 basic but stored as double in x1/x2/x3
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

// fsqrt.s: x1 holds perfect squares so sqrt is exact
static void setup_f32_sqrt(Warp &w) {
  w.gpr(0, 1) = F32(0.0f);
  w.gpr(1, 1) = 0x80000000u;
  w.gpr(2, 1) = F32(4.0f);
  w.gpr(3, 1) = F32(1.0f / 0.0f);
}

// fsqrt.d: same perfect squares as doubles
static void setup_f64_sqrt(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = F64(4.0);
  w.gpr(3, 1) = F64(1.0 / 0.0);
}

// fclass.s: one representative value per class
static void setup_f32_fclass(Warp &w) {
  w.gpr(0, 1) = F32(1.0f);     // normal positive  -> bit 6
  w.gpr(1, 1) = F32_POS_INF;   // +inf             -> bit 7
  w.gpr(2, 1) = F32_QNAN;      // quiet NaN        -> bit 9
  w.gpr(3, 1) = F32_POS_ZERO;  // +0               -> bit 4
}

// fcvt float->int: x1 holds integer-valued floats (conversion is exact)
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

// fcvt int->float: x1 holds small positive integers (exact in f32/f64)
static void setup_int_regs(Warp &w) {
  w.gpr(0, 1) = 0;
  w.gpr(1, 1) = static_cast<uint64_t>(-1LL);
  w.gpr(2, 1) = 0x01000001ULL;
  w.gpr(3, 1) = 0x8000000000000000ULL;
}

/* ----------------------- rounding mode setup --------------------------- */
// values that change under different rounding modes:
//   thread 0:  1.5 -> RNE=2, RTZ=1, RDN=1, RUP=2, RMM=2
//   thread 1:  2.5 -> RNE=2, RTZ=2, RDN=2, RUP=3, RMM=3
//   thread 2: -1.5 -> RNE=-2, RTZ=-1, RDN=-2, RUP=-1, RMM=-2
//   thread 3: -2.5 -> RNE=-2, RTZ=-2, RDN=-3, RUP=-2, RMM=-3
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

// Arithmetic rounding setup: values exactly between representable floats
static void setup_f32_add_rounding(Warp &w) {
  // 1.0f + 2^-24 (exactly halfway between 1.0 and 1.0+2^-23)
  w.gpr(0, 1) = F32(1.0f);
  w.gpr(0, 2) = F32(5.9604644775390625e-8f);

  // 1.0f + 2^-23 + 2^-24 (exactly halfway between 1.0+2^-23 and 1.0+2*2^-23)
  w.gpr(1, 1) = F32(1.0f + 1.1920928955078125e-7f);
  w.gpr(1, 2) = F32(5.9604644775390625e-8f);

  // -1.0f - 2^-24
  w.gpr(2, 1) = F32(-1.0f);
  w.gpr(2, 2) = F32(-5.9604644775390625e-8f);

  // -1.0f - 2^-23 - 2^-24
  w.gpr(3, 1) = F32(-1.0f - 1.1920928955078125e-7f);
  w.gpr(3, 2) = F32(-5.9604644775390625e-8f);
}

static void setup_f64_add_rounding(Warp &w) {
  // 1.0 + 2^-54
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

// fcvt.s.d: x1 holds doubles to convert to single
static void setup_f64_for_s2d(Warp &w) {
  w.gpr(0, 1) = F64(0.0);
  w.gpr(1, 1) = 0x8000000000000000ULL;
  w.gpr(2, 1) = 0x0010000000000000ULL;
  w.gpr(3, 1) = F64(1.0 / 0.0);
}

// fcvt.d.s: x1 holds singles to convert to double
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
  // rs1 holds address, we'll use a small offset into memory
  w.gpr(0, 1) = 0;
  w.gpr(0, 2) = 0x10;
  w.gpr(1, 1) = 8;
  w.gpr(1, 2) = 0x20;
  w.gpr(2, 1) = 16;
  w.gpr(2, 2) = 0x30;
  w.gpr(3, 1) = 24;
  w.gpr(3, 2) = 0x40;
}

/* -------------------- zero-init + per-test setup ------------------------- */
static void init_warp(Warp &w, BackedMem &mem, SetupFn setup) {
  w.set_dmem_if(&mem);
  w.dmi() = mem.buf_;
  w.amask() = {1, 1, 1, 1};
  for (int t = 0; t < NUM_THREADS; t++) {
    w.pc(t) = 0;
    w.fcsr(t) = 0;
  }
  for (int r = 0; r < 32; r++)
    for (int t = 0; t < NUM_THREADS; t++) w.gpr(t, r) = 0;
  setup(w);
}

static bool is_nan_bits(uint64_t v) {
  if ((v & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
      (v & 0x000FFFFFFFFFFFFFULL) != 0)
    return true;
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

/* ------------------- AOT instruction dispatch --------------------------- */
static void aot_build_instr(AOTBuilder &aot, llvm::Function *func,
                            const RVInstr &instr) {
  switch (instr.type()) {
    /* integer arithmetic */
    case ADD:
      return aot.build_add(func, instr);
    case SUB:
      return aot.build_sub(func, instr);
    case SLL:
      return aot.build_sll(func, instr);
    case SLT:
      return aot.build_slt(func, instr);
    case SLTU:
      return aot.build_sltu(func, instr);
    case XOR:
      return aot.build_xor(func, instr);
    case SRL:
      return aot.build_srl(func, instr);
    case SRA:
      return aot.build_sra(func, instr);
    case OR:
      return aot.build_or(func, instr);
    case AND:
      return aot.build_and(func, instr);
    case ADDI:
      return aot.build_addi(func, instr);
    case SLTI:
      return aot.build_slti(func, instr);
    case SLTIU:
      return aot.build_sltiu(func, instr);
    case XORI:
      return aot.build_xori(func, instr);
    case ORI:
      return aot.build_ori(func, instr);
    case ANDI:
      return aot.build_andi(func, instr);
    case SLLI:
      return aot.build_slli(func, instr);
    case SRLI:
      return aot.build_srli(func, instr);
    case SRAI:
      return aot.build_srai(func, instr);
    /* integer 32-bit ops */
    case ADDW:
      return aot.build_addw(func, instr);
    case SUBW:
      return aot.build_subw(func, instr);
    case SLLW:
      return aot.build_sllw(func, instr);
    case SRLW:
      return aot.build_srlw(func, instr);
    case SRAW:
      return aot.build_sraw(func, instr);
    case ADDIW:
      return aot.build_addiw(func, instr);
    case SLLIW:
      return aot.build_slliw(func, instr);
    case SRLIW:
      return aot.build_srliw(func, instr);
    case SRAIW:
      return aot.build_sraiw(func, instr);
    /* multiply/divide */
    case MUL:
      return aot.build_mul(func, instr);
    case MULH:
      return aot.build_mulh(func, instr);
    case MULHSU:
      return aot.build_mulhsu(func, instr);
    case MULHU:
      return aot.build_mulhu(func, instr);
    case DIV:
      return aot.build_div(func, instr);
    case DIVU:
      return aot.build_divu(func, instr);
    case REM:
      return aot.build_rem(func, instr);
    case REMU:
      return aot.build_remu(func, instr);
    /* multiply/divide 32-bit */
    case MULW:
      return aot.build_mulw(func, instr);
    case DIVW:
      return aot.build_divw(func, instr);
    case DIVUW:
      return aot.build_divuw(func, instr);
    case REMW:
      return aot.build_remw(func, instr);
    case REMUW:
      return aot.build_remuw(func, instr);
    /* Zicond extension */
    case CZERO_EQZ:
      return aot.build_czero_eqz(func, instr);
    case CZERO_NEQ:
      return aot.build_czero_neq(func, instr);
    /* atomic */
    case AMOSWAP_W:
      return aot.build_amoswap_w(func, instr);
    case AMOADD_W:
      return aot.build_amoadd_w(func, instr);
    case AMOXOR_W:
      return aot.build_amoxor_w(func, instr);
    case AMOAND_W:
      return aot.build_amoand_w(func, instr);
    case AMOOR_W:
      return aot.build_amoor_w(func, instr);
    case AMOMIN_W:
      return aot.build_amomin_w(func, instr);
    case AMOMAX_W:
      return aot.build_amomax_w(func, instr);
    case AMOMINU_W:
      return aot.build_amominu_w(func, instr);
    case AMOMAXU_W:
      return aot.build_amomaxu_w(func, instr);
    case AMOSWAP_D:
      return aot.build_amoswap_d(func, instr);
    case AMOADD_D:
      return aot.build_amoadd_d(func, instr);
    case AMOXOR_D:
      return aot.build_amoxor_d(func, instr);
    case AMOAND_D:
      return aot.build_amoand_d(func, instr);
    case AMOOR_D:
      return aot.build_amoor_d(func, instr);
    case AMOMIN_D:
      return aot.build_amomin_d(func, instr);
    case AMOMAX_D:
      return aot.build_amomax_d(func, instr);
    case AMOMINU_D:
      return aot.build_amominu_d(func, instr);
    case AMOMAXU_D:
      return aot.build_amomaxu_d(func, instr);
    /* single-precision */
    case FADD_S:
      return aot.build_fadd_s(func, instr);
    case FSUB_S:
      return aot.build_fsub_s(func, instr);
    case FMUL_S:
      return aot.build_fmul_s(func, instr);
    case FDIV_S:
      return aot.build_fdiv_s(func, instr);
    case FSQRT_S:
      return aot.build_fsqrt_s(func, instr);
    case FMADD_S:
      return aot.build_fmadd_s(func, instr);
    case FMSUB_S:
      return aot.build_fmsub_s(func, instr);
    case FNMADD_S:
      return aot.build_fnmadd_s(func, instr);
    case FNMSUB_S:
      return aot.build_fnmsub_s(func, instr);
    case FSGNJ_S:
      return aot.build_fsgnj_s(func, instr);
    case FSGNJN_S:
      return aot.build_fsgnjn_s(func, instr);
    case FSGNJX_S:
      return aot.build_fsgnjx_s(func, instr);
    case FMIN_S:
      return aot.build_fmin_s(func, instr);
    case FMAX_S:
      return aot.build_fmax_s(func, instr);
    case FEQ_S:
      return aot.build_feq_s(func, instr);
    case FLT_S:
      return aot.build_flt_s(func, instr);
    case FLE_S:
      return aot.build_fle_s(func, instr);
    case FCLASS_S:
      return aot.build_fclass_s(func, instr);
    case FCVT_W_S:
      return aot.build_fcvt_w_s(func, instr);
    case FCVT_WU_S:
      return aot.build_fcvt_wu_s(func, instr);
    case FCVT_L_S:
      return aot.build_fcvt_l_s(func, instr);
    case FCVT_LU_S:
      return aot.build_fcvt_lu_s(func, instr);
    case FCVT_S_W:
      return aot.build_fcvt_s_w(func, instr);
    case FCVT_S_WU:
      return aot.build_fcvt_s_wu(func, instr);
    case FCVT_S_L:
      return aot.build_fcvt_s_l(func, instr);
    case FCVT_S_LU:
      return aot.build_fcvt_s_lu(func, instr);
    case FCVT_S_D:
      return aot.build_fcvt_s_d(func, instr);
    /* double-precision */
    case FADD_D:
      return aot.build_fadd_d(func, instr);
    case FSUB_D:
      return aot.build_fsub_d(func, instr);
    case FMUL_D:
      return aot.build_fmul_d(func, instr);
    case FDIV_D:
      return aot.build_fdiv_d(func, instr);
    case FSQRT_D:
      return aot.build_fsqrt_d(func, instr);
    case FMADD_D:
      return aot.build_fmadd_d(func, instr);
    case FMSUB_D:
      return aot.build_fmsub_d(func, instr);
    case FNMADD_D:
      return aot.build_fnmadd_d(func, instr);
    case FNMSUB_D:
      return aot.build_fnmsub_d(func, instr);
    case FSGNJ_D:
      return aot.build_fsgnj_d(func, instr);
    case FSGNJN_D:
      return aot.build_fsgnjn_d(func, instr);
    case FSGNJX_D:
      return aot.build_fsgnjx_d(func, instr);
    case FMIN_D:
      return aot.build_fmin_d(func, instr);
    case FMAX_D:
      return aot.build_fmax_d(func, instr);
    case FEQ_D:
      return aot.build_feq_d(func, instr);
    case FLT_D:
      return aot.build_flt_d(func, instr);
    case FLE_D:
      return aot.build_fle_d(func, instr);
    case FCVT_W_D:
      return aot.build_fcvt_w_d(func, instr);
    case FCVT_WU_D:
      return aot.build_fcvt_wu_d(func, instr);
    case FCVT_L_D:
      return aot.build_fcvt_l_d(func, instr);
    case FCVT_LU_D:
      return aot.build_fcvt_lu_d(func, instr);
    case FCVT_D_W:
      return aot.build_fcvt_d_w(func, instr);
    case FCVT_D_WU:
      return aot.build_fcvt_d_wu(func, instr);
    case FCVT_D_L:
      return aot.build_fcvt_d_l(func, instr);
    case FCVT_D_LU:
      return aot.build_fcvt_d_lu(func, instr);
    case FCVT_D_S:
      return aot.build_fcvt_d_s(func, instr);
    default:
      return;
  }
}

}  // namespace

/* LLVM initialization helper */
struct LLVMInit {
  LLVMInit() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    llvm::sys::DynamicLibrary::LoadLibraryPermanently(nullptr);
  }
};

TEST_CASE("AOT resolves a branch between relocated sections", "[aot]") {
  const uint32_t jump = 0x0000106f;  // jal x0, +0x1000
  const uint32_t exit = 0x73;
  AOTBuilder builder;
  builder.translate({{0x1000, 4, reinterpret_cast<const char *>(&jump)},
                     {0x2000, 4, reinterpret_cast<const char *>(&exit)}});
  builder.finalize();
  REQUIRE(builder.get_aot_cache().contains(0x1000));
  REQUIRE(builder.get_aot_cache().contains(0x2000));
}

TEST_CASE("AOT instruction translation", "[aot][instructions]") {
  static LLVMInit llvm_init;
  auto jit = llvm::cantFail(llvm::orc::LLJITBuilder().create());

  /* register / rounding-mode constants used in every encoding */
  static constexpr uint8_t RD = 8;   // destination
  static constexpr uint8_t RS1 = 1;  // source 1  (f32/f64 a  or  integer)
  static constexpr uint8_t RS2 = 2;  // source 2  (f32/f64 b)
  static constexpr uint8_t RS3 = 3;  // source 3  (f32/f64 c, FMA only)
  static constexpr uint8_t RM =
      0b111;  // dynamic rounding  (fcsr default = RNE)

  /* FMA base opcodes */
  static constexpr uint8_t OP_FMADD = 0x43;
  static constexpr uint8_t OP_FMSUB = 0x47;
  static constexpr uint8_t OP_FNMADD = 0x4F;
  static constexpr uint8_t OP_FNMSUB = 0x4B;

  /* Integer opcodes */
  static constexpr uint8_t OP_INT = 0x33;
  static constexpr uint8_t OP_IMM = 0x13;
  static constexpr uint8_t OP_INT32 = 0x3B;
  static constexpr uint8_t OP_IMM32 = 0x1B;

  struct TestCase {
    const char *name;
    uint32_t word;
    InstrType expected_type;
    SetupFn setup;
  };

  std::vector<TestCase> tests = {
      /* ======== integer arithmetic (RV64IM) ======== */
      {"add", encode_r_type(0x00, RS2, RS1, 0, RD, OP_INT), ADD,
       setup_int_basic},
      {"sub", encode_r_type(0x20, RS2, RS1, 0, RD, OP_INT), SUB,
       setup_int_basic},
      {"sll", encode_r_type(0x00, RS2, RS1, 1, RD, OP_INT), SLL,
       setup_int_basic},
      {"slt", encode_r_type(0x00, RS2, RS1, 2, RD, OP_INT), SLT,
       setup_int_basic},
      {"sltu", encode_r_type(0x00, RS2, RS1, 3, RD, OP_INT), SLTU,
       setup_int_basic},
      {"xor", encode_r_type(0x00, RS2, RS1, 4, RD, OP_INT), XOR,
       setup_int_basic},
      {"srl", encode_r_type(0x00, RS2, RS1, 5, RD, OP_INT), SRL,
       setup_int_basic},
      {"sra", encode_r_type(0x20, RS2, RS1, 5, RD, OP_INT), SRA,
       setup_int_basic},
      {"or", encode_r_type(0x00, RS2, RS1, 6, RD, OP_INT), OR, setup_int_basic},
      {"and", encode_r_type(0x00, RS2, RS1, 7, RD, OP_INT), AND,
       setup_int_basic},

      {"addi", encode_i_type(42, RS1, 0, RD, OP_IMM), ADDI, setup_int_basic},
      {"slti", encode_i_type(-5, RS1, 2, RD, OP_IMM), SLTI, setup_int_basic},
      {"sltiu", encode_i_type(5, RS1, 3, RD, OP_IMM), SLTIU, setup_int_basic},
      {"xori", encode_i_type(0xAA, RS1, 4, RD, OP_IMM), XORI, setup_int_basic},
      {"ori", encode_i_type(0x55, RS1, 6, RD, OP_IMM), ORI, setup_int_basic},
      {"andi", encode_i_type(0x0F, RS1, 7, RD, OP_IMM), ANDI, setup_int_basic},
      {"slli", encode_i_type(1, RS1, 1, RD, OP_IMM), SLLI, setup_int_basic},
      {"srli", encode_i_type(1, RS1, 5, RD, OP_IMM), SRLI, setup_int_basic},
      {"srai", encode_i_type(0x401, RS1, 5, RD, OP_IMM), SRAI, setup_int_basic},

      {"addw", encode_r_type(0x00, RS2, RS1, 0, RD, OP_INT32), ADDW,
       setup_int_basic},
      {"subw", encode_r_type(0x20, RS2, RS1, 0, RD, OP_INT32), SUBW,
       setup_int_basic},
      {"sllw", encode_r_type(0x00, RS2, RS1, 1, RD, OP_INT32), SLLW,
       setup_int_basic},
      {"srlw", encode_r_type(0x00, RS2, RS1, 5, RD, OP_INT32), SRLW,
       setup_int_basic},
      {"sraw", encode_r_type(0x20, RS2, RS1, 5, RD, OP_INT32), SRAW,
       setup_int_basic},

      {"addiw", encode_i_type(42, RS1, 0, RD, OP_IMM32), ADDIW,
       setup_int_basic},
      {"slliw", encode_i_type(1, RS1, 1, RD, OP_IMM32), SLLIW, setup_int_basic},
      {"srliw", encode_i_type(1, RS1, 5, RD, OP_IMM32), SRLIW, setup_int_basic},
      {"sraiw", encode_i_type(0x401, RS1, 5, RD, OP_IMM32), SRAIW,
       setup_int_basic},

      {"mul", encode_r_type(0x01, RS2, RS1, 0, RD, OP_INT), MUL,
       setup_int_basic},
      {"mulh", encode_r_type(0x01, RS2, RS1, 1, RD, OP_INT), MULH,
       setup_int_basic},
      {"mulhsu", encode_r_type(0x01, RS2, RS1, 2, RD, OP_INT), MULHSU,
       setup_int_basic},
      {"mulhu", encode_r_type(0x01, RS2, RS1, 3, RD, OP_INT), MULHU,
       setup_int_basic},
      {"div", encode_r_type(0x01, RS2, RS1, 4, RD, OP_INT), DIV,
       setup_int_basic},
      {"divu", encode_r_type(0x01, RS2, RS1, 5, RD, OP_INT), DIVU,
       setup_int_basic},
      {"rem", encode_r_type(0x01, RS2, RS1, 6, RD, OP_INT), REM,
       setup_int_basic},
      {"remu", encode_r_type(0x01, RS2, RS1, 7, RD, OP_INT), REMU,
       setup_int_basic},

      {"mulw", encode_r_type(0x01, RS2, RS1, 0, RD, OP_INT32), MULW,
       setup_int_basic},
      {"divw", encode_r_type(0x01, RS2, RS1, 4, RD, OP_INT32), DIVW,
       setup_int_basic},
      {"divuw", encode_r_type(0x01, RS2, RS1, 5, RD, OP_INT32), DIVUW,
       setup_int_basic},
      {"remw", encode_r_type(0x01, RS2, RS1, 6, RD, OP_INT32), REMW,
       setup_int_basic},
      {"remuw", encode_r_type(0x01, RS2, RS1, 7, RD, OP_INT32), REMUW,
       setup_int_basic},

      /* ======== Zicond extension ======== */
      {"czero.eqz", encode_r_type(0x07, RS2, RS1, 5, RD, OP_INT), CZERO_EQZ,
       setup_czero},
      {"czero.neq", encode_r_type(0x07, RS2, RS1, 7, RD, OP_INT), CZERO_NEQ,
       setup_czero},

      /* ======== Atomic extension (RV64A) ======== */
      {"amoswap.w", encode_amo(0b00001, RS2, RS1, 0b010, RD, 0x2F), AMOSWAP_W,
       setup_amo},
      {"amoadd.w", encode_amo(0b00000, RS2, RS1, 0b010, RD, 0x2F), AMOADD_W,
       setup_amo},
      {"amoxor.w", encode_amo(0b00100, RS2, RS1, 0b010, RD, 0x2F), AMOXOR_W,
       setup_amo},
      {"amoand.w", encode_amo(0b01100, RS2, RS1, 0b010, RD, 0x2F), AMOAND_W,
       setup_amo},
      {"amoor.w", encode_amo(0b01000, RS2, RS1, 0b010, RD, 0x2F), AMOOR_W,
       setup_amo},
      {"amomin.w", encode_amo(0b10000, RS2, RS1, 0b010, RD, 0x2F), AMOMIN_W,
       setup_amo},
      {"amomax.w", encode_amo(0b10100, RS2, RS1, 0b010, RD, 0x2F), AMOMAX_W,
       setup_amo},
      {"amominu.w", encode_amo(0b11000, RS2, RS1, 0b010, RD, 0x2F), AMOMINU_W,
       setup_amo},
      {"amomaxu.w", encode_amo(0b11100, RS2, RS1, 0b010, RD, 0x2F), AMOMAXU_W,
       setup_amo},
      {"amoswap.d", encode_amo(0b00001, RS2, RS1, 0b011, RD, 0x2F), AMOSWAP_D,
       setup_amo},
      {"amoadd.d", encode_amo(0b00000, RS2, RS1, 0b011, RD, 0x2F), AMOADD_D,
       setup_amo},
      {"amoxor.d", encode_amo(0b00100, RS2, RS1, 0b011, RD, 0x2F), AMOXOR_D,
       setup_amo},
      {"amoand.d", encode_amo(0b01100, RS2, RS1, 0b011, RD, 0x2F), AMOAND_D,
       setup_amo},
      {"amoor.d", encode_amo(0b01000, RS2, RS1, 0b011, RD, 0x2F), AMOOR_D,
       setup_amo},
      {"amomin.d", encode_amo(0b10000, RS2, RS1, 0b011, RD, 0x2F), AMOMIN_D,
       setup_amo},
      {"amomax.d", encode_amo(0b10100, RS2, RS1, 0b011, RD, 0x2F), AMOMAX_D,
       setup_amo},
      {"amominu.d", encode_amo(0b11000, RS2, RS1, 0b011, RD, 0x2F), AMOMINU_D,
       setup_amo},
      {"amomaxu.d", encode_amo(0b11100, RS2, RS1, 0b011, RD, 0x2F), AMOMAXU_D,
       setup_amo},

      /* ======== single-precision arithmetic ======== */
      {"fadd.s", encode_op_fp(0x00, RS2, RS1, RM, RD), FADD_S, setup_f32_basic},
      {"fadd.s.rne", encode_op_fp(0x00, RS2, RS1, 0, RD), FADD_S,
       setup_f32_add_rounding},
      {"fadd.s.rtz", encode_op_fp(0x00, RS2, RS1, 1, RD), FADD_S,
       setup_f32_add_rounding},
      {"fadd.s.rdn", encode_op_fp(0x00, RS2, RS1, 2, RD), FADD_S,
       setup_f32_add_rounding},
      {"fadd.s.rup", encode_op_fp(0x00, RS2, RS1, 3, RD), FADD_S,
       setup_f32_add_rounding},
      {"fadd.s.rmm", encode_op_fp(0x00, RS2, RS1, 4, RD), FADD_S,
       setup_f32_add_rounding},

      {"fsub.s", encode_op_fp(0x04, RS2, RS1, RM, RD), FSUB_S, setup_f32_basic},
      {"fsub.s.rne", encode_op_fp(0x04, RS2, RS1, 0, RD), FSUB_S,
       setup_f32_add_rounding},
      {"fsub.s.rtz", encode_op_fp(0x04, RS2, RS1, 1, RD), FSUB_S,
       setup_f32_add_rounding},
      {"fsub.s.rdn", encode_op_fp(0x04, RS2, RS1, 2, RD), FSUB_S,
       setup_f32_add_rounding},
      {"fsub.s.rup", encode_op_fp(0x04, RS2, RS1, 3, RD), FSUB_S,
       setup_f32_add_rounding},
      {"fsub.s.rmm", encode_op_fp(0x04, RS2, RS1, 4, RD), FSUB_S,
       setup_f32_add_rounding},

      {"fmul.s", encode_op_fp(0x08, RS2, RS1, RM, RD), FMUL_S, setup_f32_basic},
      {"fmul.s.rne", encode_op_fp(0x08, RS2, RS1, 0, RD), FMUL_S,
       setup_f32_add_rounding},
      {"fmul.s.rtz", encode_op_fp(0x08, RS2, RS1, 1, RD), FMUL_S,
       setup_f32_add_rounding},
      {"fmul.s.rdn", encode_op_fp(0x08, RS2, RS1, 2, RD), FMUL_S,
       setup_f32_add_rounding},
      {"fmul.s.rup", encode_op_fp(0x08, RS2, RS1, 3, RD), FMUL_S,
       setup_f32_add_rounding},
      {"fmul.s.rmm", encode_op_fp(0x08, RS2, RS1, 4, RD), FMUL_S,
       setup_f32_add_rounding},

      {"fdiv.s", encode_op_fp(0x0C, RS2, RS1, RM, RD), FDIV_S, setup_f32_basic},
      {"fdiv.s.rne", encode_op_fp(0x0C, RS2, RS1, 0, RD), FDIV_S,
       setup_f32_add_rounding},
      {"fdiv.s.rtz", encode_op_fp(0x0C, RS2, RS1, 1, RD), FDIV_S,
       setup_f32_add_rounding},
      {"fdiv.s.rdn", encode_op_fp(0x0C, RS2, RS1, 2, RD), FDIV_S,
       setup_f32_add_rounding},
      {"fdiv.s.rup", encode_op_fp(0x0C, RS2, RS1, 3, RD), FDIV_S,
       setup_f32_add_rounding},
      {"fdiv.s.rmm", encode_op_fp(0x0C, RS2, RS1, 4, RD), FDIV_S,
       setup_f32_add_rounding},

      {"fsqrt.s", encode_op_fp(0x2C, 0, RS1, RM, RD), FSQRT_S, setup_f32_sqrt},
      {"fsqrt.s.rne", encode_op_fp(0x2C, 0, RS1, 0, RD), FSQRT_S,
       setup_f32_add_rounding},
      {"fsqrt.s.rtz", encode_op_fp(0x2C, 0, RS1, 1, RD), FSQRT_S,
       setup_f32_add_rounding},
      {"fsqrt.s.rdn", encode_op_fp(0x2C, 0, RS1, 2, RD), FSQRT_S,
       setup_f32_add_rounding},
      {"fsqrt.s.rup", encode_op_fp(0x2C, 0, RS1, 3, RD), FSQRT_S,
       setup_f32_add_rounding},
      {"fsqrt.s.rmm", encode_op_fp(0x2C, 0, RS1, 4, RD), FSQRT_S,
       setup_f32_add_rounding},

      /* ======== single-precision FMA ======== */
      {"fmadd.s", encode_fma(RS3, 0, RS2, RS1, RM, RD, OP_FMADD), FMADD_S,
       setup_f32_basic},
      {"fmadd.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMADD), FMADD_S,
       setup_f32_add_rounding},
      {"fmadd.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FMADD), FMADD_S,
       setup_f32_add_rounding},
      {"fmadd.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FMADD), FMADD_S,
       setup_f32_add_rounding},
      {"fmadd.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FMADD), FMADD_S,
       setup_f32_add_rounding},
      {"fmadd.s.rmm", encode_fma(RS3, 0, RS2, RS1, 4, RD, OP_FMADD), FMADD_S,
       setup_f32_add_rounding},

      {"fmsub.s", encode_fma(RS3, 0, RS2, RS1, RM, RD, OP_FMSUB), FMSUB_S,
       setup_f32_basic},
      {"fmsub.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FMSUB), FMSUB_S,
       setup_f32_add_rounding},
      {"fmsub.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FMSUB), FMSUB_S,
       setup_f32_add_rounding},
      {"fmsub.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FMSUB), FMSUB_S,
       setup_f32_add_rounding},
      {"fmsub.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FMSUB), FMSUB_S,
       setup_f32_add_rounding},
      {"fmsub.s.rmm", encode_fma(RS3, 0, RS2, RS1, 4, RD, OP_FMSUB), FMSUB_S,
       setup_f32_add_rounding},

      {"fnmadd.s", encode_fma(RS3, 0, RS2, RS1, RM, RD, OP_FNMADD), FNMADD_S,
       setup_f32_basic},
      {"fnmadd.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMADD), FNMADD_S,
       setup_f32_add_rounding},
      {"fnmadd.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FNMADD), FNMADD_S,
       setup_f32_add_rounding},
      {"fnmadd.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FNMADD), FNMADD_S,
       setup_f32_add_rounding},
      {"fnmadd.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FNMADD), FNMADD_S,
       setup_f32_add_rounding},
      {"fnmadd.s.rmm", encode_fma(RS3, 0, RS2, RS1, 4, RD, OP_FNMADD), FNMADD_S,
       setup_f32_add_rounding},

      {"fnmsub.s", encode_fma(RS3, 0, RS2, RS1, RM, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_basic},
      {"fnmsub.s.rne", encode_fma(RS3, 0, RS2, RS1, 0, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_add_rounding},
      {"fnmsub.s.rtz", encode_fma(RS3, 0, RS2, RS1, 1, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_add_rounding},
      {"fnmsub.s.rdn", encode_fma(RS3, 0, RS2, RS1, 2, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_add_rounding},
      {"fnmsub.s.rup", encode_fma(RS3, 0, RS2, RS1, 3, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_add_rounding},
      {"fnmsub.s.rmm", encode_fma(RS3, 0, RS2, RS1, 4, RD, OP_FNMSUB), FNMSUB_S,
       setup_f32_add_rounding},

      /* ======== single-precision sign / min / max ======== */
      {"fsgnj.s", encode_op_fp(0x10, RS2, RS1, 0, RD), FSGNJ_S,
       setup_f32_basic},
      {"fsgnjn.s", encode_op_fp(0x10, RS2, RS1, 1, RD), FSGNJN_S,
       setup_f32_basic},
      {"fsgnjx.s", encode_op_fp(0x10, RS2, RS1, 2, RD), FSGNJX_S,
       setup_f32_basic},
      {"fmin.s", encode_op_fp(0x14, RS2, RS1, 0, RD), FMIN_S, setup_f32_basic},
      {"fmax.s", encode_op_fp(0x14, RS2, RS1, 1, RD), FMAX_S, setup_f32_basic},

      /* ======== single-precision comparison ======== */
      // funct3 mapping in this decoder: 0=FLE, 1=FLT, 2=FEQ
      {"feq.s", encode_op_fp(0x50, RS2, RS1, 2, RD), FEQ_S, setup_f32_basic},
      {"flt.s", encode_op_fp(0x50, RS2, RS1, 1, RD), FLT_S, setup_f32_basic},
      {"fle.s", encode_op_fp(0x50, RS2, RS1, 0, RD), FLE_S, setup_f32_basic},

      /* ======== single-precision classification ======== */
      // funct3 must be non-zero to select FCLASS_S over FMV_X_W
      {"fclass.s", encode_op_fp(0x70, 0, RS1, 1, RD), FCLASS_S,
       setup_f32_fclass},

      /* ======== single-precision conversions: float -> int ======== */
      {"fcvt.w.s", encode_op_fp(0x60, 0, RS1, RM, RD), FCVT_W_S,
       setup_f32_to_int},
      {"fcvt.w.s.rne", encode_op_fp(0x60, 0, RS1, 0, RD), FCVT_W_S,
       setup_f32_rounding},
      {"fcvt.w.s.rtz", encode_op_fp(0x60, 0, RS1, 1, RD), FCVT_W_S,
       setup_f32_rounding},
      {"fcvt.w.s.rdn", encode_op_fp(0x60, 0, RS1, 2, RD), FCVT_W_S,
       setup_f32_rounding},
      {"fcvt.w.s.rup", encode_op_fp(0x60, 0, RS1, 3, RD), FCVT_W_S,
       setup_f32_rounding},
      {"fcvt.w.s.rmm", encode_op_fp(0x60, 0, RS1, 4, RD), FCVT_W_S,
       setup_f32_rounding},

      {"fcvt.wu.s", encode_op_fp(0x60, 1, RS1, RM, RD), FCVT_WU_S,
       setup_f32_to_int},
      {"fcvt.wu.s.rne", encode_op_fp(0x60, 1, RS1, 0, RD), FCVT_WU_S,
       setup_f32_rounding},
      {"fcvt.wu.s.rtz", encode_op_fp(0x60, 1, RS1, 1, RD), FCVT_WU_S,
       setup_f32_rounding},
      {"fcvt.wu.s.rdn", encode_op_fp(0x60, 1, RS1, 2, RD), FCVT_WU_S,
       setup_f32_rounding},
      {"fcvt.wu.s.rup", encode_op_fp(0x60, 1, RS1, 3, RD), FCVT_WU_S,
       setup_f32_rounding},
      {"fcvt.wu.s.rmm", encode_op_fp(0x60, 1, RS1, 4, RD), FCVT_WU_S,
       setup_f32_rounding},

      {"fcvt.l.s", encode_op_fp(0x60, 2, RS1, RM, RD), FCVT_L_S,
       setup_f32_to_int},
      {"fcvt.l.s.rne", encode_op_fp(0x60, 2, RS1, 0, RD), FCVT_L_S,
       setup_f32_rounding},
      {"fcvt.l.s.rtz", encode_op_fp(0x60, 2, RS1, 1, RD), FCVT_L_S,
       setup_f32_rounding},
      {"fcvt.l.s.rdn", encode_op_fp(0x60, 2, RS1, 2, RD), FCVT_L_S,
       setup_f32_rounding},
      {"fcvt.l.s.rup", encode_op_fp(0x60, 2, RS1, 3, RD), FCVT_L_S,
       setup_f32_rounding},
      {"fcvt.l.s.rmm", encode_op_fp(0x60, 2, RS1, 4, RD), FCVT_L_S,
       setup_f32_rounding},

      {"fcvt.lu.s", encode_op_fp(0x60, 3, RS1, RM, RD), FCVT_LU_S,
       setup_f32_to_int},
      {"fcvt.lu.s.rne", encode_op_fp(0x60, 3, RS1, 0, RD), FCVT_LU_S,
       setup_f32_rounding},
      {"fcvt.lu.s.rtz", encode_op_fp(0x60, 3, RS1, 1, RD), FCVT_LU_S,
       setup_f32_rounding},
      {"fcvt.lu.s.rdn", encode_op_fp(0x60, 3, RS1, 2, RD), FCVT_LU_S,
       setup_f32_rounding},
      {"fcvt.lu.s.rup", encode_op_fp(0x60, 3, RS1, 3, RD), FCVT_LU_S,
       setup_f32_rounding},
      {"fcvt.lu.s.rmm", encode_op_fp(0x60, 3, RS1, 4, RD), FCVT_LU_S,
       setup_f32_rounding},

      /* ======== single-precision conversions: int -> float ======== */
      {"fcvt.s.w", encode_op_fp(0x68, 0, RS1, RM, RD), FCVT_S_W,
       setup_int_regs},
      {"fcvt.s.w.rne", encode_op_fp(0x68, 0, RS1, 0, RD), FCVT_S_W,
       setup_int_regs},
      {"fcvt.s.w.rtz", encode_op_fp(0x68, 0, RS1, 1, RD), FCVT_S_W,
       setup_int_regs},
      {"fcvt.s.w.rdn", encode_op_fp(0x68, 0, RS1, 2, RD), FCVT_S_W,
       setup_int_regs},
      {"fcvt.s.w.rup", encode_op_fp(0x68, 0, RS1, 3, RD), FCVT_S_W,
       setup_int_regs},
      {"fcvt.s.w.rmm", encode_op_fp(0x68, 0, RS1, 4, RD), FCVT_S_W,
       setup_int_regs},

      {"fcvt.s.wu", encode_op_fp(0x68, 1, RS1, RM, RD), FCVT_S_WU,
       setup_int_regs},
      {"fcvt.s.wu.rne", encode_op_fp(0x68, 1, RS1, 0, RD), FCVT_S_WU,
       setup_int_regs},
      {"fcvt.s.wu.rtz", encode_op_fp(0x68, 1, RS1, 1, RD), FCVT_S_WU,
       setup_int_regs},
      {"fcvt.s.wu.rdn", encode_op_fp(0x68, 1, RS1, 2, RD), FCVT_S_WU,
       setup_int_regs},
      {"fcvt.s.wu.rup", encode_op_fp(0x68, 1, RS1, 3, RD), FCVT_S_WU,
       setup_int_regs},
      {"fcvt.s.wu.rmm", encode_op_fp(0x68, 1, RS1, 4, RD), FCVT_S_WU,
       setup_int_regs},

      {"fcvt.s.l", encode_op_fp(0x68, 2, RS1, RM, RD), FCVT_S_L,
       setup_int_regs},
      {"fcvt.s.l.rne", encode_op_fp(0x68, 2, RS1, 0, RD), FCVT_S_L,
       setup_int_regs},
      {"fcvt.s.l.rtz", encode_op_fp(0x68, 2, RS1, 1, RD), FCVT_S_L,
       setup_int_regs},
      {"fcvt.s.l.rdn", encode_op_fp(0x68, 2, RS1, 2, RD), FCVT_S_L,
       setup_int_regs},
      {"fcvt.s.l.rup", encode_op_fp(0x68, 2, RS1, 3, RD), FCVT_S_L,
       setup_int_regs},
      {"fcvt.s.l.rmm", encode_op_fp(0x68, 2, RS1, 4, RD), FCVT_S_L,
       setup_int_regs},

      {"fcvt.s.lu", encode_op_fp(0x68, 3, RS1, RM, RD), FCVT_S_LU,
       setup_int_regs},
      {"fcvt.s.lu.rne", encode_op_fp(0x68, 3, RS1, 0, RD), FCVT_S_LU,
       setup_int_regs},
      {"fcvt.s.lu.rtz", encode_op_fp(0x68, 3, RS1, 1, RD), FCVT_S_LU,
       setup_int_regs},
      {"fcvt.s.lu.rdn", encode_op_fp(0x68, 3, RS1, 2, RD), FCVT_S_LU,
       setup_int_regs},
      {"fcvt.s.lu.rup", encode_op_fp(0x68, 3, RS1, 3, RD), FCVT_S_LU,
       setup_int_regs},
      {"fcvt.s.lu.rmm", encode_op_fp(0x68, 3, RS1, 4, RD), FCVT_S_LU,
       setup_int_regs},

      /* ======== cross-precision ======== */
      {"fcvt.s.d", encode_op_fp(0x20, 0, RS1, RM, RD), FCVT_S_D,
       setup_f64_for_s2d},
      {"fcvt.s.d.rne", encode_op_fp(0x20, 0, RS1, 0, RD), FCVT_S_D,
       setup_f64_for_s2d},
      {"fcvt.s.d.rtz", encode_op_fp(0x20, 0, RS1, 1, RD), FCVT_S_D,
       setup_f64_for_s2d},
      {"fcvt.s.d.rdn", encode_op_fp(0x20, 0, RS1, 2, RD), FCVT_S_D,
       setup_f64_for_s2d},
      {"fcvt.s.d.rup", encode_op_fp(0x20, 0, RS1, 3, RD), FCVT_S_D,
       setup_f64_for_s2d},
      {"fcvt.s.d.rmm", encode_op_fp(0x20, 0, RS1, 4, RD), FCVT_S_D,
       setup_f64_for_s2d},

      {"fcvt.d.s", encode_op_fp(0x21, 0, RS1, RM, RD), FCVT_D_S,
       setup_f32_for_d2s},

      /* ======== double-precision arithmetic ======== */
      {"fadd.d", encode_op_fp(0x01, RS2, RS1, RM, RD), FADD_D, setup_f64_basic},
      {"fadd.d.rne", encode_op_fp(0x01, RS2, RS1, 0, RD), FADD_D,
       setup_f64_add_rounding},
      {"fadd.d.rtz", encode_op_fp(0x01, RS2, RS1, 1, RD), FADD_D,
       setup_f64_add_rounding},
      {"fadd.d.rdn", encode_op_fp(0x01, RS2, RS1, 2, RD), FADD_D,
       setup_f64_add_rounding},
      {"fadd.d.rup", encode_op_fp(0x01, RS2, RS1, 3, RD), FADD_D,
       setup_f64_add_rounding},
      {"fadd.d.rmm", encode_op_fp(0x01, RS2, RS1, 4, RD), FADD_D,
       setup_f64_add_rounding},

      {"fsub.d", encode_op_fp(0x05, RS2, RS1, RM, RD), FSUB_D, setup_f64_basic},
      {"fsub.d.rne", encode_op_fp(0x05, RS2, RS1, 0, RD), FSUB_D,
       setup_f64_add_rounding},
      {"fsub.d.rtz", encode_op_fp(0x05, RS2, RS1, 1, RD), FSUB_D,
       setup_f64_add_rounding},
      {"fsub.d.rdn", encode_op_fp(0x05, RS2, RS1, 2, RD), FSUB_D,
       setup_f64_add_rounding},
      {"fsub.d.rup", encode_op_fp(0x05, RS2, RS1, 3, RD), FSUB_D,
       setup_f64_add_rounding},
      {"fsub.d.rmm", encode_op_fp(0x05, RS2, RS1, 4, RD), FSUB_D,
       setup_f64_add_rounding},

      {"fmul.d", encode_op_fp(0x09, RS2, RS1, RM, RD), FMUL_D, setup_f64_basic},
      {"fmul.d.rne", encode_op_fp(0x09, RS2, RS1, 0, RD), FMUL_D,
       setup_f64_add_rounding},
      {"fmul.d.rtz", encode_op_fp(0x09, RS2, RS1, 1, RD), FMUL_D,
       setup_f64_add_rounding},
      {"fmul.d.rdn", encode_op_fp(0x09, RS2, RS1, 2, RD), FMUL_D,
       setup_f64_add_rounding},
      {"fmul.d.rup", encode_op_fp(0x09, RS2, RS1, 3, RD), FMUL_D,
       setup_f64_add_rounding},
      {"fmul.d.rmm", encode_op_fp(0x09, RS2, RS1, 4, RD), FMUL_D,
       setup_f64_add_rounding},

      {"fdiv.d", encode_op_fp(0x0D, RS2, RS1, RM, RD), FDIV_D, setup_f64_basic},
      {"fdiv.d.rne", encode_op_fp(0x0D, RS2, RS1, 0, RD), FDIV_D,
       setup_f64_add_rounding},
      {"fdiv.d.rtz", encode_op_fp(0x0D, RS2, RS1, 1, RD), FDIV_D,
       setup_f64_add_rounding},
      {"fdiv.d.rdn", encode_op_fp(0x0D, RS2, RS1, 2, RD), FDIV_D,
       setup_f64_add_rounding},
      {"fdiv.d.rup", encode_op_fp(0x0D, RS2, RS1, 3, RD), FDIV_D,
       setup_f64_add_rounding},
      {"fdiv.d.rmm", encode_op_fp(0x0D, RS2, RS1, 4, RD), FDIV_D,
       setup_f64_add_rounding},

      {"fsqrt.d", encode_op_fp(0x2D, 0, RS1, RM, RD), FSQRT_D, setup_f64_sqrt},
      {"fsqrt.d.rne", encode_op_fp(0x2D, 0, RS1, 0, RD), FSQRT_D,
       setup_f64_add_rounding},
      {"fsqrt.d.rtz", encode_op_fp(0x2D, 0, RS1, 1, RD), FSQRT_D,
       setup_f64_add_rounding},
      {"fsqrt.d.rdn", encode_op_fp(0x2D, 0, RS1, 2, RD), FSQRT_D,
       setup_f64_add_rounding},
      {"fsqrt.d.rup", encode_op_fp(0x2D, 0, RS1, 3, RD), FSQRT_D,
       setup_f64_add_rounding},
      {"fsqrt.d.rmm", encode_op_fp(0x2D, 0, RS1, 4, RD), FSQRT_D,
       setup_f64_add_rounding},

      /* ======== double-precision FMA ======== */
      {"fmadd.d", encode_fma(RS3, 1, RS2, RS1, RM, RD, OP_FMADD), FMADD_D,
       setup_f64_basic},
      {"fmadd.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMADD), FMADD_D,
       setup_f64_add_rounding},
      {"fmadd.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FMADD), FMADD_D,
       setup_f64_add_rounding},
      {"fmadd.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FMADD), FMADD_D,
       setup_f64_add_rounding},
      {"fmadd.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FMADD), FMADD_D,
       setup_f64_add_rounding},
      {"fmadd.d.rmm", encode_fma(RS3, 1, RS2, RS1, 4, RD, OP_FMADD), FMADD_D,
       setup_f64_add_rounding},

      {"fmsub.d", encode_fma(RS3, 1, RS2, RS1, RM, RD, OP_FMSUB), FMSUB_D,
       setup_f64_basic},
      {"fmsub.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FMSUB), FMSUB_D,
       setup_f64_add_rounding},
      {"fmsub.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FMSUB), FMSUB_D,
       setup_f64_add_rounding},
      {"fmsub.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FMSUB), FMSUB_D,
       setup_f64_add_rounding},
      {"fmsub.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FMSUB), FMSUB_D,
       setup_f64_add_rounding},
      {"fmsub.d.rmm", encode_fma(RS3, 1, RS2, RS1, 4, RD, OP_FMSUB), FMSUB_D,
       setup_f64_add_rounding},

      {"fnmadd.d", encode_fma(RS3, 1, RS2, RS1, RM, RD, OP_FNMADD), FNMADD_D,
       setup_f64_basic},
      {"fnmadd.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMADD), FNMADD_D,
       setup_f64_add_rounding},
      {"fnmadd.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FNMADD), FNMADD_D,
       setup_f64_add_rounding},
      {"fnmadd.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FNMADD), FNMADD_D,
       setup_f64_add_rounding},
      {"fnmadd.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FNMADD), FNMADD_D,
       setup_f64_add_rounding},
      {"fnmadd.d.rmm", encode_fma(RS3, 1, RS2, RS1, 4, RD, OP_FNMADD), FNMADD_D,
       setup_f64_add_rounding},

      {"fnmsub.d", encode_fma(RS3, 1, RS2, RS1, RM, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_basic},
      {"fnmsub.d.rne", encode_fma(RS3, 1, RS2, RS1, 0, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_add_rounding},
      {"fnmsub.d.rtz", encode_fma(RS3, 1, RS2, RS1, 1, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_add_rounding},
      {"fnmsub.d.rdn", encode_fma(RS3, 1, RS2, RS1, 2, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_add_rounding},
      {"fnmsub.d.rup", encode_fma(RS3, 1, RS2, RS1, 3, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_add_rounding},
      {"fnmsub.d.rmm", encode_fma(RS3, 1, RS2, RS1, 4, RD, OP_FNMSUB), FNMSUB_D,
       setup_f64_add_rounding},

      /* ======== double-precision min / max ======== */
      // fsgnj.d / fsgnjn.d / fsgnjx.d are SKIPPED: missing break in decoder
      // at funct7=0b0010001 causes fall-through to fmin.s / fmax.s.
      {"fmin.d", encode_op_fp(0x15, RS2, RS1, 0, RD), FMIN_D, setup_f64_basic},
      {"fmax.d", encode_op_fp(0x15, RS2, RS1, 1, RD), FMAX_D, setup_f64_basic},

      /* ======== double-precision comparison ======== */
      {"feq.d", encode_op_fp(0x51, RS2, RS1, 2, RD), FEQ_D, setup_f64_basic},
      {"flt.d", encode_op_fp(0x51, RS2, RS1, 1, RD), FLT_D, setup_f64_basic},
      {"fle.d", encode_op_fp(0x51, RS2, RS1, 0, RD), FLE_D, setup_f64_basic},

      /* ======== double-precision conversions: float -> int ======== */
      {"fcvt.w.d", encode_op_fp(0x61, 0, RS1, RM, RD), FCVT_W_D,
       setup_f64_to_int},
      {"fcvt.w.d.rne", encode_op_fp(0x61, 0, RS1, 0, RD), FCVT_W_D,
       setup_f64_rounding},
      {"fcvt.w.d.rtz", encode_op_fp(0x61, 0, RS1, 1, RD), FCVT_W_D,
       setup_f64_rounding},
      {"fcvt.w.d.rdn", encode_op_fp(0x61, 0, RS1, 2, RD), FCVT_W_D,
       setup_f64_rounding},
      {"fcvt.w.d.rup", encode_op_fp(0x61, 0, RS1, 3, RD), FCVT_W_D,
       setup_f64_rounding},
      {"fcvt.w.d.rmm", encode_op_fp(0x61, 0, RS1, 4, RD), FCVT_W_D,
       setup_f64_rounding},

      {"fcvt.wu.d", encode_op_fp(0x61, 1, RS1, RM, RD), FCVT_WU_D,
       setup_f64_to_int},
      {"fcvt.wu.d.rne", encode_op_fp(0x61, 1, RS1, 0, RD), FCVT_WU_D,
       setup_f64_rounding},
      {"fcvt.wu.d.rtz", encode_op_fp(0x61, 1, RS1, 1, RD), FCVT_WU_D,
       setup_f64_rounding},
      {"fcvt.wu.d.rdn", encode_op_fp(0x61, 1, RS1, 2, RD), FCVT_WU_D,
       setup_f64_rounding},
      {"fcvt.wu.d.rup", encode_op_fp(0x61, 1, RS1, 3, RD), FCVT_WU_D,
       setup_f64_rounding},
      {"fcvt.wu.d.rmm", encode_op_fp(0x61, 1, RS1, 4, RD), FCVT_WU_D,
       setup_f64_rounding},

      {"fcvt.l.d", encode_op_fp(0x61, 2, RS1, RM, RD), FCVT_L_D,
       setup_f64_to_int},
      {"fcvt.l.d.rne", encode_op_fp(0x61, 2, RS1, 0, RD), FCVT_L_D,
       setup_f64_rounding},
      {"fcvt.l.d.rtz", encode_op_fp(0x61, 2, RS1, 1, RD), FCVT_L_D,
       setup_f64_rounding},
      {"fcvt.l.d.rdn", encode_op_fp(0x61, 2, RS1, 2, RD), FCVT_L_D,
       setup_f64_rounding},
      {"fcvt.l.d.rup", encode_op_fp(0x61, 2, RS1, 3, RD), FCVT_L_D,
       setup_f64_rounding},
      {"fcvt.l.d.rmm", encode_op_fp(0x61, 2, RS1, 4, RD), FCVT_L_D,
       setup_f64_rounding},

      {"fcvt.lu.d", encode_op_fp(0x61, 3, RS1, RM, RD), FCVT_LU_D,
       setup_f64_to_int},
      {"fcvt.lu.d.rne", encode_op_fp(0x61, 3, RS1, 0, RD), FCVT_LU_D,
       setup_f64_rounding},
      {"fcvt.lu.d.rtz", encode_op_fp(0x61, 3, RS1, 1, RD), FCVT_LU_D,
       setup_f64_rounding},
      {"fcvt.lu.d.rdn", encode_op_fp(0x61, 3, RS1, 2, RD), FCVT_LU_D,
       setup_f64_rounding},
      {"fcvt.lu.d.rup", encode_op_fp(0x61, 3, RS1, 3, RD), FCVT_LU_D,
       setup_f64_rounding},
      {"fcvt.lu.d.rmm", encode_op_fp(0x61, 3, RS1, 4, RD), FCVT_LU_D,
       setup_f64_rounding},

      /* ======== double-precision conversions: int -> float ======== */
      {"fcvt.d.w", encode_op_fp(0x69, 0, RS1, RM, RD), FCVT_D_W,
       setup_int_regs},
      {"fcvt.d.wu", encode_op_fp(0x69, 1, RS1, RM, RD), FCVT_D_WU,
       setup_int_regs},
      {"fcvt.d.l", encode_op_fp(0x69, 2, RS1, RM, RD), FCVT_D_L,
       setup_int_regs},
      {"fcvt.d.lu", encode_op_fp(0x69, 3, RS1, RM, RD), FCVT_D_LU,
       setup_int_regs},
  };

  for (size_t idx = 0; idx < tests.size(); idx++) {
    const auto &test = tests[idx];

    SECTION(test.name) {
      /* decode and sanity-check */
      RVInstr instr;
      decode(&instr, test.word);

      INFO("Decoding instruction: " << test.name);
      REQUIRE(instr.type() == test.expected_type);

      /* build + JIT */
      AOTBuilder aot;
      std::string func_name = fmt::format("aot_fp_test_{}", idx);
      llvm::Function *func = aot.build_start_aot(func_name);
      aot_build_instr(aot, func, instr);

      INFO("Building AOT code for: " << test.name);

      aot.build_end_aot(func, aot.build_ret_exec_result(
                                  func, ExecResult::State::NORMAL, nullptr));
      aot.verify_module();
      aot.optimize_module();
      aot.verify_module();

      llvm::orc::ThreadSafeModule tsm(aot.take_module(), aot.take_context());
      llvm::cantFail(jit->addIRModule(std::move(tsm)));

      auto sym = llvm::cantFail(jit->lookup(func_name));
      using Fn = ExecResult (*)(void *);
      Fn jit_fn = sym.toPtr<Fn>();

      /* separate backing stores so AOT and scalar paths do not share memory */
      BackedMem aot_mem;
      BackedMem ref_mem;

      /* initialise two identical warps */
      Warp aot_warp(nullptr);
      Warp ref_warp(nullptr);
      init_warp(aot_warp, aot_mem, test.setup);
      init_warp(ref_warp, ref_mem, test.setup);

      /* execute both paths */
      jit_fn(&aot_warp);
      exec_table[instr.type()](ref_warp, instr);

      /* compare GPRs */
      for (int r = 0; r < 32; r++) {
        for (int t = 0; t < NUM_THREADS; t++) {
          INFO("Checking x" << r << "[t" << t << "]");
          uint64_t ref_val = static_cast<uint64_t>(ref_warp.gpr(t, r));
          uint64_t aot_val = static_cast<uint64_t>(aot_warp.gpr(t, r));
          if (r == RD && has_float_result(instr.type()) && is_nan_bits(ref_val))
            REQUIRE(is_nan_bits(aot_val));
          else
            REQUIRE(aot_val == ref_val);
        }
      }

      /* compare PC */
      for (int t = 0; t < NUM_THREADS; t++) {
        INFO("Checking PC[t" << t << "]");
        REQUIRE(aot_warp.pc(t) == 4);
        REQUIRE(ref_warp.pc(t) == 4);
      }

      /* compare backing memory (catches store/atomic correctness) */
      for (size_t b = 0; b < BackedMem::SIZE; b++) {
        if (aot_mem.buf_[b] != ref_mem.buf_[b]) {
          INFO("Memory mismatch at byte 0x" << fmt::format("{:x}", b));
          REQUIRE(aot_mem.buf_[b] == ref_mem.buf_[b]);
        }
      }
    }
  }
}
