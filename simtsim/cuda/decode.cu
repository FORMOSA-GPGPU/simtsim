#include <cstdint>

#include "decode.cuh"
#include "instr.cuh"

namespace cuda {

__device__ static inline uint32_t decode_opcode(uint32_t word) {
  return (word & BIT_OPCODE);
}

__device__ static inline uint32_t decode_func3(uint32_t word) {
  return (word & BIT_FUNC3) >> 12;
}

__device__ static inline uint32_t decode_func6(uint32_t word) {
  return (word & BIT_FUNC6) >> 26;
}

__device__ static inline uint32_t decode_func7(uint32_t word) {
  return (word & BIT_FUNC7) >> 25;
}

__device__ static inline uint32_t decode_func2(uint32_t word) {
  return (word & BIT_FUNC2) >> 25;
}

__device__ static inline uint32_t decode_rs2(uint32_t word) {
  return (word & BIT_RS2) >> 20;
}

__device__ static inline uint32_t decode_func5(uint32_t word) {
  return (word & BIT_RS3) >> 27;
}

__device__ static inline void decode_opimm(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::ADDI;
      break;
    case 0b001:
      instr.type = InstrType::SLLI;
      break;
    case 0b010:
      instr.type = InstrType::SLTI;
      break;
    case 0b011:
      instr.type = InstrType::SLTIU;
      break;
    case 0b100:
      instr.type = InstrType::XORI;
      break;
    case 0b101:
      instr.type = decode_func6(word) ? InstrType::SRAI : InstrType::SRLI;
      break;
    case 0b110:
      instr.type = InstrType::ORI;
      break;
    case 0b111:
      instr.type = InstrType::ANDI;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_opimm32(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::ADDIW;
      break;
    case 0b001:
      instr.type = InstrType::SLLIW;
      break;
    case 0b101:
      instr.type = decode_func6(word) ? InstrType::SRAIW : InstrType::SRLIW;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_op(RVInstr &instr, uint32_t word) {
  if (decode_func7(word) == 0b111) {
    switch (decode_func3(word)) {
      case 0b101:
        instr.type = InstrType::CZERO_EQZ;
        break;
      case 0b111:
        instr.type = InstrType::CZERO_NEQ;
        break;
      default:
        instr.type = InstrType::UNDEF;
        break;
    }
  } else if (decode_func7(word) == 1) {
    switch (decode_func3(word)) {
      case 0b000:
        instr.type = InstrType::MUL;
        break;
      case 0b001:
        instr.type = InstrType::MULH;
        break;
      case 0b010:
        instr.type = InstrType::MULHSU;
        break;
      case 0b011:
        instr.type = InstrType::MULHU;
        break;
      case 0b100:
        instr.type = InstrType::DIV;
        break;
      case 0b101:
        instr.type = InstrType::DIVU;
        break;
      case 0b110:
        instr.type = InstrType::REM;
        break;
      case 0b111:
        instr.type = InstrType::REMU;
        break;
      default:
        instr.type = InstrType::UNDEF;
        break;
    }
  } else {
    switch (decode_func3(word)) {
      case 0b000:
        instr.type = decode_func7(word) ? InstrType::SUB : InstrType::ADD;
        break;
      case 0b001:
        instr.type = InstrType::SLL;
        break;
      case 0b010:
        instr.type = InstrType::SLT;
        break;
      case 0b011:
        instr.type = InstrType::SLTU;
        break;
      case 0b100:
        instr.type = InstrType::XOR;
        break;
      case 0b101:
        instr.type = decode_func7(word) ? InstrType::SRA : InstrType::SRL;
        break;
      case 0b110:
        instr.type = InstrType::OR;
        break;
      case 0b111:
        instr.type = InstrType::AND;
        break;
      default:
        instr.type = InstrType::UNDEF;
        break;
    }
  }
}

__device__ static inline void decode_op32(RVInstr &instr, uint32_t word) {
  if (decode_func7(word) == 1) {
    switch (decode_func3(word)) {
      case 0b000:
        instr.type = InstrType::MULW;
        break;
      case 0b100:
        instr.type = InstrType::DIVW;
        break;
      case 0b101:
        instr.type = InstrType::DIVUW;
        break;
      case 0b110:
        instr.type = InstrType::REMW;
        break;
      case 0b111:
        instr.type = InstrType::REMUW;
        break;
      default:
        instr.type = InstrType::UNDEF;
        break;
    }
  } else {
    switch (decode_func3(word)) {
      case 0b000:
        instr.type = decode_func7(word) ? InstrType::SUBW : InstrType::ADDW;
        break;
      case 0b001:
        instr.type = InstrType::SLLW;
        break;
      case 0b101:
        instr.type = decode_func7(word) ? InstrType::SRAW : InstrType::SRLW;
        break;
      default:
        instr.type = InstrType::UNDEF;
        break;
    }
  }
}

__device__ static inline void decode_branch(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::BEQ;
      break;
    case 0b001:
      instr.type = InstrType::BNE;
      break;
    case 0b100:
      instr.type = InstrType::BLT;
      break;
    case 0b101:
      instr.type = InstrType::BGE;
      break;
    case 0b110:
      instr.type = InstrType::BLTU;
      break;
    case 0b111:
      instr.type = InstrType::BGEU;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_load(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::LB;
      break;
    case 0b001:
      instr.type = InstrType::LH;
      break;
    case 0b010:
      instr.type = InstrType::LW;
      break;
    case 0b011:
      instr.type = InstrType::LD;
      break;
    case 0b100:
      instr.type = InstrType::LBU;
      break;
    case 0b101:
      instr.type = InstrType::LHU;
      break;
    case 0b110:
      instr.type = InstrType::LWU;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_store(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::SB;
      break;
    case 0b001:
      instr.type = InstrType::SH;
      break;
    case 0b010:
      instr.type = InstrType::SW;
      break;
    case 0b011:
      instr.type = InstrType::SD;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_system(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      if (decode_rs2(word) == 1) {
        instr.type = InstrType::EBREAK;
      } else if (decode_rs2(word) == 0) {
        instr.type = InstrType::ECALL;
      } else {
        instr.type = InstrType::UNDEF;
      }
      break;
    case 0b001:
      instr.type = InstrType::CSRRW;
      break;
    case 0b010:
      instr.type = InstrType::CSRRS;
      break;
    case 0b011:
      instr.type = InstrType::CSRRC;
      break;
    case 0b101:
      instr.type = InstrType::CSRRWI;
      break;
    case 0b110:
      instr.type = InstrType::CSRRSI;
      break;
    case 0b111:
      instr.type = InstrType::CSRRCI;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_opfp(RVInstr &instr, uint32_t word) {
  switch (decode_func7(word)) {
    case 0b0000000:
      instr.type = InstrType::FADD_S;
      break;
    case 0b0000001:
      instr.type = InstrType::FADD_D;
      break;
    case 0b0000100:
      instr.type = InstrType::FSUB_S;
      break;
    case 0b0000101:
      instr.type = InstrType::FSUB_D;
      break;
    case 0b0001000:
      instr.type = InstrType::FMUL_S;
      break;
    case 0b0001001:
      instr.type = InstrType::FMUL_D;
      break;
    case 0b0001100:
      instr.type = InstrType::FDIV_S;
      break;
    case 0b0001101:
      instr.type = InstrType::FDIV_D;
      break;
    case 0b0101100:
      instr.type = InstrType::FSQRT_S;
      break;
    case 0b0101101:
      instr.type = InstrType::FSQRT_D;
      break;
    case 0b0010000:
      switch (decode_func3(word)) {
        case 0:
          instr.type = InstrType::FSGNJ_S;
          break;
        case 1:
          instr.type = InstrType::FSGNJN_S;
          break;
        case 2:
          instr.type = InstrType::FSGNJX_S;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b0010001:
      switch (decode_func3(word)) {
        case 0:
          instr.type = InstrType::FSGNJ_D;
          break;
        case 1:
          instr.type = InstrType::FSGNJN_D;
          break;
        case 2:
          instr.type = InstrType::FSGNJX_D;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b0010100:
      instr.type = decode_func3(word) ? InstrType::FMAX_S : InstrType::FMIN_S;
      break;
    case 0b0010101:
      instr.type = decode_func3(word) ? InstrType::FMAX_D : InstrType::FMIN_D;
      break;
    case 0b1100000:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr.type = InstrType::FCVT_W_S;
          break;
        case 0b00001:
          instr.type = InstrType::FCVT_WU_S;
          break;
        case 0b00010:
          instr.type = InstrType::FCVT_L_S;
          break;
        case 0b00011:
          instr.type = InstrType::FCVT_LU_S;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1100001:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr.type = InstrType::FCVT_W_D;
          break;
        case 0b00001:
          instr.type = InstrType::FCVT_WU_D;
          break;
        case 0b00010:
          instr.type = InstrType::FCVT_L_D;
          break;
        case 0b00011:
          instr.type = InstrType::FCVT_LU_D;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1110000:
      instr.type =
          decode_func3(word) ? InstrType::FCLASS_S : InstrType::FMV_X_W;
      break;
    case 0b1110001:
      instr.type =
          decode_func3(word) ? InstrType::FCLASS_D : InstrType::FMV_X_D;
      break;
    case 0b1010000:
      switch (decode_func3(word)) {
        case 0:
          instr.type = InstrType::FLE_S;
          break;
        case 1:
          instr.type = InstrType::FLT_S;
          break;
        case 2:
          instr.type = InstrType::FEQ_S;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1010001:
      switch (decode_func3(word)) {
        case 0:
          instr.type = InstrType::FLE_D;
          break;
        case 1:
          instr.type = InstrType::FLT_D;
          break;
        case 2:
          instr.type = InstrType::FEQ_D;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1101000:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr.type = InstrType::FCVT_S_W;
          break;
        case 0b00001:
          instr.type = InstrType::FCVT_S_WU;
          break;
        case 0b00010:
          instr.type = InstrType::FCVT_S_L;
          break;
        case 0b00011:
          instr.type = InstrType::FCVT_S_LU;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1101001:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr.type = InstrType::FCVT_D_W;
          break;
        case 0b00001:
          instr.type = InstrType::FCVT_D_WU;
          break;
        case 0b00010:
          instr.type = InstrType::FCVT_D_L;
          break;
        case 0b00011:
          instr.type = InstrType::FCVT_D_LU;
          break;
        default:
          instr.type = InstrType::UNDEF;
          break;
      }
      break;
    case 0b1111000:
      instr.type = InstrType::FMV_W_X;
      break;
    case 0b1111001:
      instr.type = InstrType::FMV_D_X;
      break;
    case 0b0100000:
      instr.type = InstrType::FCVT_S_D;
      break;
    case 0b0100001:
      instr.type = InstrType::FCVT_D_S;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_fload(RVInstr &instr, uint32_t word) {
  if (decode_func3(word) == 0b010) {
    instr.type = InstrType::FLW;
  } else if (decode_func3(word) == 0b011) {
    instr.type = InstrType::FLD;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_fstore(RVInstr &instr, uint32_t word) {
  if (decode_func3(word) == 0b010) {
    instr.type = InstrType::FSW;
  } else if (decode_func3(word) == 0b011) {
    instr.type = InstrType::FSD;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_fmadd(RVInstr &instr, uint32_t word) {
  if (decode_func2(word) == 1) {
    instr.type = InstrType::FMADD_D;
  } else if (decode_func2(word) == 0) {
    instr.type = InstrType::FMADD_S;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_fmsub(RVInstr &instr, uint32_t word) {
  if (decode_func2(word) == 1) {
    instr.type = InstrType::FMSUB_D;
  } else if (decode_func2(word) == 0) {
    instr.type = InstrType::FMSUB_S;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_fnmadd(RVInstr &instr, uint32_t word) {
  if (decode_func2(word) == 1) {
    instr.type = InstrType::FNMADD_D;
  } else if (decode_func2(word) == 0) {
    instr.type = InstrType::FNMADD_S;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_fnmsub(RVInstr &instr, uint32_t word) {
  if (decode_func2(word) == 1) {
    instr.type = InstrType::FNMSUB_D;
  } else if (decode_func2(word) == 0) {
    instr.type = InstrType::FNMSUB_S;
  } else {
    instr.type = InstrType::UNDEF;
  }
}

__device__ static inline void decode_custom1(RVInstr &instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr.type = InstrType::FSA_PRI_RESET;
      break;
    case 0b001:
      instr.type = InstrType::FSA_BAR;
      break;
    case 0b011:
      instr.type = InstrType::FSA_PRI_LOWER_N;
      break;
    case 0b101:
      instr.type = InstrType::FSA_PRI_RAISE_N;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_amo(RVInstr &instr, uint32_t word) {
  switch (decode_func5(word)) {
    case 0b00000:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOADD_W
                                               : InstrType::AMOADD_D;
      break;
    case 0b00001:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOSWAP_W
                                               : InstrType::AMOSWAP_D;
      break;
    case 0b00100:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOXOR_W
                                               : InstrType::AMOXOR_D;
      break;
    case 0b01100:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOAND_W
                                               : InstrType::AMOAND_D;
      break;
    case 0b01000:
      instr.type =
          decode_func3(word) == 0b010 ? InstrType::AMOOR_W : InstrType::AMOOR_D;
      break;
    case 0b10000:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOMIN_W
                                               : InstrType::AMOMIN_D;
      break;
    case 0b10100:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOMAX_W
                                               : InstrType::AMOMAX_D;
      break;
    case 0b11000:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOMINU_W
                                               : InstrType::AMOMINU_D;
      break;
    case 0b11100:
      instr.type = decode_func3(word) == 0b010 ? InstrType::AMOMAXU_W
                                               : InstrType::AMOMAXU_D;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ static inline void decode_custom0(RVInstr &instr, uint32_t word) {
  switch (decode_func2(word)) {
    case 0:
      instr.type = InstrType::GFX_ROP;
      break;
    case 1:
      instr.type = InstrType::GFX_TEX;
      break;
    case 2:
      instr.type = InstrType::FSA_SWAP;
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}

__device__ void decode(RVInstr &instr, uint32_t word) {
  instr.word = word;
  switch (decode_opcode(word)) {
    case 0b1000011:
      decode_fmadd(instr, word);
      break;
    case 0b1000111:
      decode_fmsub(instr, word);
      break;
    case 0b1001111:
      decode_fnmadd(instr, word);
      break;
    case 0b1001011:
      decode_fnmsub(instr, word);
      break;
    case 0b0000111:
      decode_fload(instr, word);
      break;
    case 0b0100111:
      decode_fstore(instr, word);
      break;
    case 0b1010011:
      decode_opfp(instr, word);
      break;
    case 0b0110111:
      instr.type = InstrType::LUI;
      break;
    case 0b0010111:
      instr.type = InstrType::AUIPC;
      break;
    case 0b0010011:
      decode_opimm(instr, word);
      break;
    case 0b0011011:
      decode_opimm32(instr, word);
      break;
    case 0b0110011:
      decode_op(instr, word);
      break;
    case 0b0111011:
      decode_op32(instr, word);
      break;
    case 0b1101111:
      instr.type = InstrType::JAL;
      break;
    case 0b1100111:
      instr.type = InstrType::JALR;
      break;
    case 0b1100011:
      decode_branch(instr, word);
      break;
    case 0b0100011:
      decode_store(instr, word);
      break;
    case 0b0000011:
      decode_load(instr, word);
      break;
    case 0b1110011:
      decode_system(instr, word);
      break;
    case 0b0101011:
      decode_custom1(instr, word);
      break;
    case 0b0001011:
      decode_custom0(instr, word);
      break;
    case 0b0101111:
      decode_amo(instr, word);
      break;
    default:
      instr.type = InstrType::UNDEF;
      break;
  }
}
}  // namespace cuda
