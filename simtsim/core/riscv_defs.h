#pragma once

#include <cstdint>

enum InstrType {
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

  // Atmomic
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

enum RVExceptionCause {
  INSTRUCTION_ADDRESS_MISALIGNED = 0,
  INSTRUCTION_ACCESS_FAULT = 1,
  ILLEGAL_INSTRUCTION = 2,
  BREAKPOINT = 3,
  LOAD_ADDRESS_MISALIGNED = 4,
  LOAD_ACCESS_FAULT = 5,
  STORE_AMO_ADDRESS_MISALIGNED = 6,
  STORE_AMO_ACCESS_FAULT = 7,
  ECALL_FROM_U = 8,
  ECALL_FROM_S = 9,
  /* 10 is Reserved */
  ECALL_FROM_M = 11,
  INSTRUCTION_PAGE_FAULT = 12,
  LOAD_PAGE_FAULT = 13,
  /* 14 is Reserved */
  STORE_AMO_PAGE_FAULT = 15,
  DOUBLE_TRAP = 16,
  /* 17 is Reserved */
  SOFTWARE_CHECK = 18,
  HARDWARE_ERROR = 19
};

struct ExecSection {
  uint64_t addr;
  uint64_t size;
  const char *data;
};
