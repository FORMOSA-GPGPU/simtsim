#ifndef INSTR_CUH
#define INSTR_CUH

#include <cstdint>

namespace cuda {

enum struct InstrType;

struct RVInstr {
  RVInstr() = default;
  ~RVInstr() = default;
  uint32_t word;
  InstrType type;

  __device__ uint8_t rd() const;
  __device__ uint8_t rs1() const;
  __device__ uint8_t rs2() const;
  __device__ uint8_t rs3() const;
  __device__ uint16_t csr() const;
  __device__ uint8_t rm() const;

  __device__ int64_t i_imm() const;
  __device__ int64_t s_imm() const;
  __device__ int64_t b_imm() const;
  __device__ int64_t u_imm() const;
  __device__ int64_t j_imm() const;
};

enum struct InstrType {
  UNDEF = 0,

  // RV32I base instruction set
  LUI = 1,
  AUIPC,
  JAL,
  JALR,
  BEQ,
  BNE,
  BLT,
  BGE,
  BLTU,
  BGEU,
  LB,
  LH,
  LW,
  LBU,
  LHU,
  SB,
  SH,
  SW,
  ADDI,
  SLTI,
  SLTIU,
  XORI,
  ORI,
  ANDI,
  SLLI,
  SRLI,
  SRAI,
  ADD,
  SUB,
  SLL,
  SLT,
  SLTU,
  XOR,
  SRL,
  SRA,
  OR,
  AND,
  ECALL,
  EBREAK,

  // Zicsr standard extension
  CSRRW,
  CSRRS,
  CSRRC,
  CSRRWI,
  CSRRSI,
  CSRRCI,

  // RV32M standard extension
  MUL,
  MULH,
  MULHSU,
  MULHU,
  DIV,
  DIVU,
  REM,
  REMU,

  // RV64I base integer set (addition to RV32I)
  LWU,
  LD,
  SD,
  ADDIW,
  SLLIW,
  SRLIW,
  SRAIW,
  ADDW,
  SUBW,
  SLLW,
  SRLW,
  SRAW,

  // RV64M standard extension (addition to RV32M)
  MULW,
  DIVW,
  DIVUW,
  REMW,
  REMUW,

  // RV32F standard extension
  FLW,
  FSW,
  FMADD_S,
  FMSUB_S,
  FNMADD_S,
  FNMSUB_S,
  FADD_S,
  FSUB_S,
  FMUL_S,
  FDIV_S,
  FSQRT_S,
  FSGNJ_S,
  FSGNJN_S,
  FSGNJX_S,
  FMIN_S,
  FMAX_S,
  FCVT_W_S,
  FCVT_WU_S,
  FMV_X_W,
  FEQ_S,
  FLT_S,
  FLE_S,
  FCLASS_S,
  FCVT_S_W,
  FCVT_S_WU,
  FMV_W_X,

  // RV64F standard extension (addition to RV32F)
  FCVT_L_S,
  FCVT_LU_S,
  FCVT_S_L,
  FCVT_S_LU,

  // RV32D standard extension
  FLD,
  FSD,
  FMADD_D,
  FMSUB_D,
  FNMSUB_D,
  FNMADD_D,
  FADD_D,
  FSUB_D,
  FMUL_D,
  FDIV_D,
  FSQRT_D,
  FSGNJ_D,
  FSGNJN_D,
  FSGNJX_D,
  FMIN_D,
  FMAX_D,
  FCVT_S_D,
  FCVT_D_S,
  FEQ_D,
  FLT_D,
  FLE_D,
  FCLASS_D,
  FCVT_W_D,
  FCVT_WU_D,
  FCVT_D_W,
  FCVT_D_WU,

  // RV64D standard extension (addition to RV32D)
  FCVT_L_D,
  FCVT_LU_D,
  FMV_X_D,
  FCVT_D_L,
  FCVT_D_LU,
  FMV_D_X,

  // Zicond
  CZERO_EQZ,
  CZERO_NEQ,

  // Atomic
  AMOSWAP_W,
  AMOADD_W,
  AMOXOR_W,
  AMOAND_W,
  AMOOR_W,
  AMOMIN_W,
  AMOMAX_W,
  AMOMINU_W,
  AMOMAXU_W,
  AMOSWAP_D,
  AMOADD_D,
  AMOXOR_D,
  AMOAND_D,
  AMOOR_D,
  AMOMIN_D,
  AMOMAX_D,
  AMOMINU_D,
  AMOMAXU_D,

  // Formosa
  FSA_PRI_RAISE_N,
  FSA_PRI_LOWER_N,
  FSA_PRI_RESET,
  FSA_BAR,

  // gfx
  GFX_ROP,
  GFX_TEX,
  FSA_SWAP,

  NUMBER_OF_INSTRUCTIONS
};

enum {
  BIT_OPCODE = 0b00000000000000000000000001111111,
  BIT_RD = 0b00000000000000000000111110000000,
  BIT_FUNC3 = 0b00000000000000000111000000000000,
  BIT_RS1 = 0b00000000000011111000000000000000,
  BIT_RS2 = 0b00000001111100000000000000000000,
  BIT_RS3 = 0b11111000000000000000000000000000,
  BIT_FUNC7 = 0b11111110000000000000000000000000,
  BIT_FUNC6 = 0b11111100000000000000000000000000,
  BIT_FUNC2 = 0b00000110000000000000000000000000,
  BIT_I_IMM_11_0 = 0b11111111111100000000000000000000,
  BIT_S_IMM_11_5 = 0b11111110000000000000000000000000,
  BIT_S_IMM_4_0 = 0b00000000000000000000111110000000,
  BIT_B_IMM_12 = 0b10000000000000000000000000000000,
  BIT_B_IMM_10_5 = 0b01111110000000000000000000000000,
  BIT_B_IMM_4_1 = 0b00000000000000000000111100000000,
  BIT_B_IMM_11 = 0b00000000000000000000000010000000,
  BIT_U_IMM_31_12 = 0b11111111111111111111000000000000,
  BIT_J_IMM_20 = 0b10000000000000000000000000000000,
  BIT_J_IMM_10_1 = 0b01111111111000000000000000000000,
  BIT_J_IMM_11 = 0b00000000000100000000000000000000,
  BIT_J_IMM_19_12 = 0b00000000000011111111000000000000,
  BIT_CSRID_12 = 0b11111111111100000000000000000000
};

enum CSRField {
  /* Core */
  MCYCLE,
  MARCHID,
  MIMPID,
  CSRFIELD_CORE_END,
  /* Warp */
  MSCRATCH,
  MEPC,
  MCAUSE,
  MTVAL,
  MINSTRET,
  CSRFIELD_WARP_END,
  /* Thread */
  MHARTID,
  XLANEID,
  CSRFIELD_THREAD_END,
  CSR_UNDEF,
};

}  // namespace cuda

#endif
