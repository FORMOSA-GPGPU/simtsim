#include "decode.h"

#include "instr.h"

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

/*
    FUNC3 = iword[14:12]
*/
static inline uint32_t decode_func3(uint32_t word) {
  return (word & BIT_FUNC3) >> 12;
}

/*
  OPCODE = iword[6:0]
*/
static inline uint32_t decode_opcode(uint32_t word) {
  return (word & BIT_OPCODE);
}

/*
  RD = iword[11:7]
*/
static inline uint32_t decode_rd(uint32_t word) { return (word & BIT_RD) >> 7; }

/*
  RS1 = iword[19:15]
*/
static inline uint32_t decode_rs1(uint32_t word) {
  return (word & BIT_RS1) >> 15;
}

/*
  RS2 = iword[24:20]
*/
static inline uint32_t decode_rs2(uint32_t word) {
  return (word & BIT_RS2) >> 20;
}

static inline uint32_t decode_rs3(uint32_t word) {
  return (word & BIT_RS3) >> 27;
}

/*
  FUNC6 = iword[31:26]
*/
static inline uint32_t decode_func6(uint32_t word) {
  return (word & BIT_FUNC6) >> 26;
}

/*
  FUNC7 = iword[31:25]
*/
static inline uint32_t decode_func7(uint32_t word) {
  return (word & BIT_FUNC7) >> 25;
}

/*
  FUNC5 = iword[31:27]
*/
static inline uint32_t decode_func5(uint32_t word) { return decode_rs3(word); }

/*
  FUNC2 = iword[26:25]
*/
static inline uint32_t decode_func2(uint32_t word) {
  return (word & BIT_FUNC2) >> 25;
}

#define BIT_RANGE(instr, upper, lower) \
  (instr & (((1 << (upper - lower + 1)) - 1) << lower))
#define BIT_SLICE(instr, upper, lower) (BIT_RANGE(instr, upper, lower) >> lower)
#define BIT_SINGLE(instr, pos) (instr & (1 << pos))

/*
  ITYPE_IMM = iword[31:20] = imm[11:0] sign-extended to 32-bit
*/
static inline int64_t decode_itype_imm(uint32_t word) {
  int64_t imm = BIT_SLICE(word, 31, 20);
  return (imm << 52) >> 52;
}

/*
  STYPE_IMM = {func7, rd} = imm[11:0] sign-extended to 32-bit
*/
static inline int64_t decode_stype_imm(uint32_t word) {
  int64_t imm_11_5 = BIT_SLICE(word, 31, 25);
  int64_t imm_4_0 = BIT_SLICE(word, 11, 7);
  int64_t imm = (imm_11_5 << 5) | imm_4_0;
  return (imm << 52) >> 52;
}

/*
  BTYPE_IMM = {iword[31], iword[7], iword[30:25], iword[11:8], 1'b0} = imm[12:0]
  sign-extended to 32-bit
*/
static inline int64_t decode_btype_imm(uint32_t word) {
  int64_t bit_12 = BIT_SLICE(word, 31, 31);
  int64_t bit_11 = BIT_SLICE(word, 7, 7);
  int64_t bits_10_5 = BIT_SLICE(word, 30, 25);
  int64_t bits_4_1 = BIT_SLICE(word, 11, 8);
  int64_t imm =
      (bit_12 << 12) | (bit_11 << 11) | (bits_10_5 << 5) | (bits_4_1 << 1);
  return (imm << 51) >> 51;
}

/*
  UTYPE_IMM = iword[31:12] = imm[31:12] sign-extended to 32-bit
*/
static inline uint64_t decode_utype_imm(uint32_t word) {
  int64_t imm = BIT_RANGE(word, 31, 12);
  return (imm << 32) >> 32;
}

/*
  JTYPE_IMM = {iword[20], iword[10:1], iword[11], iword[19:12], 1'b0} =
  imm[20:0]
*/
static inline int64_t decode_jtype_imm(uint32_t word) {
  int64_t bit_20 = BIT_SLICE(word, 31, 31);
  int64_t bits_19_12 = BIT_SLICE(word, 19, 12);
  int64_t bit_11 = BIT_SLICE(word, 20, 20);
  int64_t bits_10_1 = BIT_SLICE(word, 30, 21);

  int64_t imm =
      (bit_20 << 20) | (bits_19_12 << 12) | (bit_11 << 11) | (bits_10_1 << 1);
  return (imm << 43) >> 43;
}

/*
 * inst  imm[11:5] imm[4:0]   rs1 funct3 rd opcode
 * -----+---------+----------+---+------+--+-------
 * ADDI  imm[11:0]            rs1 000    rd 0010011
 * SLLI  0000000   shamt[4:0] rs1 001    rd 0010011
 * SLTI  imm[11:0]            rs1 010    rd 0010011
 * SLTIU imm[11:0]            rs1 011    rd 0010011
 * XORI  imm[11:0]            rs1 100    rd 0010011
 * SRLI  0000000   shamt[4:0] rs1 101    rd 0010011
 * SRAI  0100000   shamt[4:0] rs1 101    rd 0010011
 * ORI   imm[11:0]            rs1 110    rd 0010011
 * ANDI  imm[11:0]            rs1 111    rd 0010011
 */
static inline void decode_opimm(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(ADDI);
      break;
    case 0b001:
      instr->set_type(SLLI);
      break;
    case 0b010:
      instr->set_type(SLTI);
      break;
    case 0b011:
      instr->set_type(SLTIU);
      break;
    case 0b100:
      instr->set_type(XORI);
      break;
    case 0b101:
      if (decode_func6(word))
        instr->set_type(SRAI);
      else
        instr->set_type(SRLI);
      break;
    case 0b110:
      instr->set_type(ORI);
      break;
    case 0b111:
      instr->set_type(ANDI);
      break;
    default:
      instr->set_type(UNDEF);
  }
  instr->set_rd(decode_rd(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_simm(decode_itype_imm(word));
}

static inline void decode_opimm32(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(ADDIW);
      break;
    case 0b001:
      instr->set_type(SLLIW);
      break;
    case 0b101:
      if (decode_func6(word))
        instr->set_type(SRAIW);
      else
        instr->set_type(SRLIW);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  instr->set_rd(decode_rd(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_simm(decode_itype_imm(word));
}

/* inst funct7  rs2 rs1 funct3 rd opcode
 * ----+-------+---+---+------+--+-------
 * ADD    0000000 rs2 rs1 000  rd 0110011
 * SUB    0100000 rs2 rs1 000  rd 0110011
 * SLL    0000000 rs2 rs1 001  rd 0110011
 * SLT    0000000 rs2 rs1 010  rd 0110011
 * SLTU   0000000 rs2 rs1 011  rd 0110011
 * XOR    0000000 rs2 rs1 100  rd 0110011
 * SRL    0000000 rs2 rs1 101  rd 0110011
 * SRA    0100000 rs2 rs1 101  rd 0110011
 * OR     0000000 rs2 rs1 110  rd 0110011
 * AND    0000000 rs2 rs1 111  rd 0110011
 * MUL    0000001 rs2 rs1 000  rd 0110011
 * MULH   0000001 rs2 rs1 001  rd 0110011
 * MULHSU 0000001 rs2 rs1 010  rd 0110011
 * MULHU  0000001 rs2 rs1 011  rd 0110011
 * DIV    0000001 rs2 rs1 100  rd 0110011
 * DIVU   0000001 rs2 rs1 101  rd 0110011
 * REM    0000001 rs2 rs1 110  rd 0110011
 * REMU   0000001 rs2 rs1 111  rd 0110011
 */
static inline void decode_op(RVInstr *instr, uint32_t word) {
  if (decode_func7(word) == 0b111) {
    switch (decode_func3(word)) {
      case 0b101:
        instr->set_type(CZERO_EQZ);
        break;
      case 0b111:
        instr->set_type(CZERO_NEQ);
        break;
    }
  } else if (decode_func7(word) == 1) {
    switch (decode_func3(word)) {
      case 0b000:
        instr->set_type(MUL);
        break;
      case 0b001:
        instr->set_type(MULH);
        break;
      case 0b010:
        instr->set_type(MULHSU);
        break;
      case 0b011:
        instr->set_type(MULHU);
        break;
      case 0b100:
        instr->set_type(DIV);
        break;
      case 0b101:
        instr->set_type(DIVU);
        break;
      case 0b110:
        instr->set_type(REM);
        break;
      case 0b111:
        instr->set_type(REMU);
        break;
      default:
        instr->set_type(UNDEF);
    }
  } else {
    switch (decode_func3(word)) {
      case 0b000:
        if (decode_func7(word))
          instr->set_type(SUB);
        else
          instr->set_type(ADD);
        break;
      case 0b001:
        instr->set_type(SLL);
        break;
      case 0b010:
        instr->set_type(SLT);
        break;
      case 0b011:
        instr->set_type(SLTU);
        break;
      case 0b100:
        instr->set_type(XOR);
        break;
      case 0b101:
        if (decode_func7(word))
          instr->set_type(SRA);
        else
          instr->set_type(SRL);
        break;
      case 0b110:
        instr->set_type(OR);
        break;
      case 0b111:
        instr->set_type(AND);
        break;
      default:
        instr->set_type(UNDEF);
    }
  }
  instr->set_rd(decode_rd(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
}

static inline void decode_op32(RVInstr *instr, uint32_t word) {
  if (decode_func7(word) == 1) {
    switch (decode_func3(word)) {
      case 0b000:
        instr->set_type(MULW);
        break;
      case 0b100:
        instr->set_type(DIVW);
        break;
      case 0b101:
        instr->set_type(DIVUW);
        break;
      case 0b110:
        instr->set_type(REMW);
        break;
      case 0b111:
        instr->set_type(REMUW);
        break;
      default:
        instr->set_type(UNDEF);
        break;
    }
  } else {
    switch (decode_func3(word)) {
      case 0b000:
        if (decode_func7(word))
          instr->set_type(SUBW);
        else
          instr->set_type(ADDW);
        break;
      case 0b001:
        instr->set_type(SLLW);
        break;
      case 0b101:
        if (decode_func7(word))
          instr->set_type(SRAW);
        else
          instr->set_type(SRLW);
        break;
      default:
        instr->set_type(UNDEF);
        break;
    }
  }
  instr->set_rd(decode_rd(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
}

/* inst imm[12] imm[10:5] rs2 rs1 funct3 imm[4:1] imm[11] opcode
 * ----+-------+---------+---+---+------+--------+-------+-------
 * BEQ  imm[12] imm[10:5] rs2 rs1  000   imm[4:1] imm[11] 1100011
 * BNE  imm[12] imm[10:5] rs2 rs1  001   imm[4:1] imm[11] 1100011
 * BLT  imm[12] imm[10:5] rs2 rs1  100   imm[4:1] imm[11] 1100011
 * BGE  imm[12] imm[10:5] rs2 rs1  101   imm[4:1] imm[11] 1100011
 * BLTU imm[12] imm[10:5] rs2 rs1  110   imm[4:1] imm[11] 1100011
 * BGEU imm[12] imm[10:5] rs2 rs1  111   imm[4:1] imm[11] 1100011
 */
static inline void decode_branch(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(BEQ);
      break;
    case 0b001:
      instr->set_type(BNE);
      break;
    case 0b100:
      instr->set_type(BLT);
      break;
    case 0b101:
      instr->set_type(BGE);
      break;
    case 0b110:
      instr->set_type(BLTU);
      break;
    case 0b111:
      instr->set_type(BGEU);
      break;
    default:
      instr->set_type(UNDEF);
  }
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_simm(decode_btype_imm(word));
}

static inline void decode_lui(RVInstr *instr, uint32_t word) {
  instr->set_type(LUI);
  instr->set_rd(decode_rd(word));
  instr->set_simm(decode_utype_imm(word));
}

static inline void decode_auipc(RVInstr *instr, uint32_t word) {
  instr->set_type(AUIPC);
  instr->set_rd(decode_rd(word));
  instr->set_simm(decode_utype_imm(word));
}

static inline void decode_jal(RVInstr *instr, uint32_t word) {
  instr->set_type(JAL);
  instr->set_rd(decode_rd(word));
  instr->set_simm(decode_jtype_imm(word));
}

static inline void decode_jalr(RVInstr *instr, uint32_t word) {
  instr->set_type(JALR);
  instr->set_rs1(decode_rs1(word));
  instr->set_rd(decode_rd(word));
  instr->set_simm(decode_itype_imm(word));
}

/* inst imm[11:0] rs1 funct3 rd opcode
 * ----+---------+---+------+--+-------
 * LB   imm[11:0] rs1 000    rd 0000011
 * LH   imm[11:0] rs1 001    rd 0000011
 * LW   imm[11:0] rs1 010    rd 0000011
 * LD   imm[11:0] rs1 011    rd 0000011
 * LBU  imm[11:0] rs1 100    rd 0000011
 * LHU  imm[11:0] rs1 101    rd 0000011
 * LWU  imm[11:0] rs1 110    rd 0000011
 */
static inline void decode_load(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(LB);
      break;
    case 0b001:
      instr->set_type(LH);
      break;
    case 0b010:
      instr->set_type(LW);
      break;
    case 0b011:
      instr->set_type(LD);
      break;
    case 0b100:
      instr->set_type(LBU);
      break;
    case 0b101:
      instr->set_type(LHU);
      break;
    case 0b110:
      instr->set_type(LWU);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  instr->set_rs1(decode_rs1(word));
  instr->set_rd(decode_rd(word));
  instr->set_simm(decode_itype_imm(word));
}

/* inst imm[11:5] rs2 rs1 funct3 imm[4:0] opcode
 * ----+---------+---+---+------+--------+-------
 * SB   imm[11:5] rs2 rs1 000    imm[4:0] 0100011
 * SH   imm[11:5] rs2 rs1 001    imm[4:0] 0100011
 * SW   imm[11:5] rs2 rs1 010    imm[4:0] 0100011
 */
static inline void decode_store(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(SB);
      break;
    case 0b001:
      instr->set_type(SH);
      break;
    case 0b010:
      instr->set_type(SW);
      break;
    case 0b011:
      instr->set_type(SD);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_simm(decode_stype_imm(word));
}

static inline void decode_custom1(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      instr->set_type(FSA_PRI_RESET);
      break;
    case 0b001:
      instr->set_type(FSA_BAR);
      break;
    case 0b011:
      instr->set_type(FSA_PRI_LOWER_N);
      break;
    case 0b101:
      instr->set_type(FSA_PRI_RAISE_N);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_simm(decode_itype_imm(word));
}

static inline void decode_custom0(RVInstr *instr, uint32_t word) {
  switch (decode_func2(word)) {
    case 0:
      instr->set_type(GFX_ROP);
      break;
    case 1:
      instr->set_type(GFX_TEX);
      break;
    case 2:
      instr->set_type(FSA_SWAP);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rs3(decode_rs3(word));
  instr->set_rd(decode_rd(word));
  instr->set_rm(decode_func3(word));
}

static inline uint16_t decode_csrid(uint32_t word) {
  return (word & BIT_CSRID_12) >> 20;
}

static inline CSRField csrid_to_field(uint32_t id) {
  switch (id) {
    case 0xB00:
      return MCYCLE;
    case 0xF12:
      return MARCHID;
    case 0xF13:
      return MIMPID;
    case 0x340:
      return MSCRATCH;
    case 0x341:
      return MSCRATCH;
    case 0x342:
      return MCAUSE;
    case 0x343:
      return MTVAL;
    case 0xB02:
      return MINSTRET;
    case 0xF14:
      return MHARTID;
    case 0xFD0:
      return XLANEID;
    default:
      return CSR_UNDEF;
  }
}

static inline void decode_system(RVInstr *instr, uint32_t word) {
  switch (decode_func3(word)) {
    case 0b000:
      if (decode_rs2(word) == 1)
        instr->set_type(EBREAK);
      else if (decode_rs2(word) == 0)
        instr->set_type(ECALL);
      else
        instr->set_type(UNDEF);
      return;
    case 0b001:
      instr->set_type(CSRRW);
      break;
    case 0b010:
      instr->set_type(CSRRS);
      break;
    case 0b011:
      instr->set_type(CSRRC);
      break;
    case 0b101:
      instr->set_type(CSRRWI);
      break;
    case 0b110:
      instr->set_type(CSRRSI);
      break;
    case 0b111:
      instr->set_type(CSRRCI);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
  /* Only CSR instructions will fall through */
  instr->set_csr(csrid_to_field(decode_csrid(word)));
  if (instr->csr() == CSR_UNDEF) instr->set_type(UNDEF);
  instr->set_rs1(decode_rs1(word));
  instr->set_rd(decode_rd(word));
  instr->set_uimm(decode_rs1(word));
}

static inline void decode_opfp(RVInstr *instr, uint32_t word) {
  switch (decode_func7(word)) {
    case 0b0000000:
      instr->set_type(FADD_S);
      break;
    case 0b0000001:
      instr->set_type(FADD_D);
      break;
    case 0b0000100:
      instr->set_type(FSUB_S);
      break;
    case 0b0000101:
      instr->set_type(FSUB_D);
      break;
    case 0b0001000:
      instr->set_type(FMUL_S);
      break;
    case 0b0001001:
      instr->set_type(FMUL_D);
      break;
    case 0b0001100:
      instr->set_type(FDIV_S);
      break;
    case 0b0001101:
      instr->set_type(FDIV_D);
      break;
    case 0b0101100:
      instr->set_type(FSQRT_S);
      break;
    case 0b0101101:
      instr->set_type(FSQRT_D);
      break;
    case 0b0010000:
      switch (decode_func3(word)) {
        case 0:
          instr->set_type(FSGNJ_S);
          break;
        case 1:
          instr->set_type(FSGNJN_S);
          break;
        case 2:
          instr->set_type(FSGNJX_S);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b0010001:
      switch (decode_func3(word)) {
        case 0:
          instr->set_type(FSGNJ_D);
          break;
        case 1:
          instr->set_type(FSGNJN_D);
          break;
        case 2:
          instr->set_type(FSGNJX_D);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b0010100:
      instr->set_type(decode_func3(word) ? FMAX_S : FMIN_S);
      break;
    case 0b0010101:
      instr->set_type(decode_func3(word) ? FMAX_D : FMIN_D);
      break;
    case 0b1100000:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr->set_type(FCVT_W_S);
          break;
        case 0b00001:
          instr->set_type(FCVT_WU_S);
          break;
        case 0b00010:
          instr->set_type(FCVT_L_S);
          break;
        case 0b00011:
          instr->set_type(FCVT_LU_S);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1100001:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr->set_type(FCVT_W_D);
          break;
        case 0b00001:
          instr->set_type(FCVT_WU_D);
          break;
        case 0b00010:
          instr->set_type(FCVT_L_D);
          break;
        case 0b00011:
          instr->set_type(FCVT_LU_D);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1110000:
      instr->set_type(decode_func3(word) ? FCLASS_S : FMV_X_W);
      break;
    case 0b1110001:
      instr->set_type(decode_func3(word) ? FCLASS_D : FMV_X_D);
      break;
    case 0b1010000:
      switch (decode_func3(word)) {
        case 0:
          instr->set_type(FLE_S);
          break;
        case 1:
          instr->set_type(FLT_S);
          break;
        case 2:
          instr->set_type(FEQ_S);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1010001:
      switch (decode_func3(word)) {
        case 0:
          instr->set_type(FLE_D);
          break;
        case 1:
          instr->set_type(FLT_D);
          break;
        case 2:
          instr->set_type(FEQ_D);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1101000:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr->set_type(FCVT_S_W);
          break;
        case 0b00001:
          instr->set_type(FCVT_S_WU);
          break;
        case 0b00010:
          instr->set_type(FCVT_S_L);
          break;
        case 0b00011:
          instr->set_type(FCVT_S_LU);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1101001:
      switch (decode_rs2(word)) {
        case 0b00000:
          instr->set_type(FCVT_D_W);
          break;
        case 0b00001:
          instr->set_type(FCVT_D_WU);
          break;
        case 0b00010:
          instr->set_type(FCVT_D_L);
          break;
        case 0b00011:
          instr->set_type(FCVT_D_LU);
          break;
        default:
          instr->set_type(UNDEF);
          break;
      }
      break;
    case 0b1111000:
      instr->set_type(FMV_W_X);
      break;
    case 0b1111001:
      instr->set_type(FMV_D_X);
      break;
    case 0b0100000:
      instr->set_type(FCVT_S_D);
      break;
    case 0b0100001:
      instr->set_type(FCVT_D_S);
      break;
    default:
      instr->set_type(UNDEF);
  }
  instr->set_rd(decode_rd(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rm(decode_func3(word));
}

static inline void decode_fload(RVInstr *instr, uint32_t word) {
  instr->set_simm(decode_itype_imm(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_rd(decode_rd(word));
  if (decode_func3(word) == 0b010)
    instr->set_type(FLW);
  else if (decode_func3(word) == 0b011)
    instr->set_type(FLD);
  else
    instr->set_type(UNDEF);
}

static inline void decode_fstore(RVInstr *instr, uint32_t word) {
  instr->set_simm(decode_stype_imm(word));
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  if (decode_func3(word) == 0b010)
    instr->set_type(FSW);
  else if (decode_func3(word) == 0b011)
    instr->set_type(FSD);
  else
    instr->set_type(UNDEF);
}

static inline void decode_fmadd(RVInstr *instr, uint32_t word) {
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rs3(decode_rs3(word));
  instr->set_rd(decode_rd(word));
  instr->set_rm(decode_func3(word));
  if (decode_func2(word) == 1)
    instr->set_type(FMADD_D);
  else if (decode_func2(word) == 0)
    instr->set_type(FMADD_S);
  else
    instr->set_type(UNDEF);
}

static inline void decode_fnmadd(RVInstr *instr, uint32_t word) {
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rs3(decode_rs3(word));
  instr->set_rd(decode_rd(word));
  instr->set_rm(decode_func3(word));
  if (decode_func2(word) == 1)
    instr->set_type(FNMADD_D);
  else if (decode_func2(word) == 0)
    instr->set_type(FNMADD_S);
  else
    instr->set_type(UNDEF);
}

static inline void decode_fmsub(RVInstr *instr, uint32_t word) {
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rs3(decode_rs3(word));
  instr->set_rd(decode_rd(word));
  instr->set_rm(decode_func3(word));
  if (decode_func2(word) == 1)
    instr->set_type(FMSUB_D);
  else if (decode_func2(word) == 0)
    instr->set_type(FMSUB_S);
  else
    instr->set_type(UNDEF);
}

static inline void decode_fnmsub(RVInstr *instr, uint32_t word) {
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rs3(decode_rs3(word));
  instr->set_rd(decode_rd(word));
  instr->set_rm(decode_func3(word));
  if (decode_func2(word) == 1)
    instr->set_type(FNMSUB_D);
  else if (decode_func2(word) == 0)
    instr->set_type(FNMSUB_S);
  else
    instr->set_type(UNDEF);
}

static inline void decode_amo(RVInstr *instr, uint32_t word) {
  instr->set_rs1(decode_rs1(word));
  instr->set_rs2(decode_rs2(word));
  instr->set_rd(decode_rd(word));
  switch (decode_func5(word)) {
    case 0b00000:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOADD_W);
      else
        instr->set_type(AMOADD_D);
      break;
    case 0b00001:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOSWAP_W);
      else
        instr->set_type(AMOSWAP_D);
      break;
    case 0b00100:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOXOR_W);
      else
        instr->set_type(AMOXOR_D);
      break;
    case 0b01100:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOAND_W);
      else
        instr->set_type(AMOAND_D);
      break;
    case 0b01000:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOOR_W);
      else
        instr->set_type(AMOOR_D);
      break;
    case 0b10000:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOMIN_W);
      else
        instr->set_type(AMOMIN_D);
      break;
    case 0b10100:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOMAX_W);
      else
        instr->set_type(AMOMAX_D);
      break;
    case 0b11000:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOMINU_W);
      else
        instr->set_type(AMOMINU_D);
      break;
    case 0b11100:
      if (decode_func3(word) == 0b010)
        instr->set_type(AMOMAXU_W);
      else
        instr->set_type(AMOMAXU_D);
      break;
    default:
      instr->set_type(UNDEF);
      break;
  }
}

/*
| Type    | Opcode      |
|---------|-------------|
| LUI     | `0b0110111` |
| AUIPC   | `0b0010111` |
| OP-IMM  | `0b0010011` |
| OP-IMM32| `0b0011011` |
| OP      | `0b0110011` |
| OP-32   | `0b0111011` |
| OPFP    | `0b1010011` |
| JAL     | `0b1101111` |
| JALR    | `0b1100111` |
| BRANCH  | `0b1100011` |
| STORE   | `0b0100011` |
| LOAD    | `0b0000011` |
| SYSTEM  | `0b1110011` |
| CUSTOM  | `0b0001011` |
*/

// The only exposed API for decode.
void decode(RVInstr *instr, uint32_t word) {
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
      decode_lui(instr, word);
      break;
    case 0b0010111:
      decode_auipc(instr, word);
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
      decode_jal(instr, word);
      break;
    case 0b1100111:
      decode_jalr(instr, word);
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
      instr->set_type(UNDEF);
      break;
  }
  instr->set_inst(word);
}

/* The original decoder assumes compiler-produced input and tolerates reserved
 * fields. A loaded compute image must raise an illegal-instruction trap for
 * reserved encodings, including graphics opcodes and FP-register operations
 * outside the Zfinx/Zdinx profile. */
bool valid_compute_encoding(const RVInstr &inst, uint32_t word) {
  if (inst.type() == UNDEF) return false;
  const unsigned funct3 = (word >> 12) & 7;
  const unsigned funct7 = word >> 25;
  const unsigned rs2 = (word >> 20) & 31;
  switch (word & 0x7f) {
    case 0x13:  // OP-IMM: RV64 shifts have a six-bit shift amount.
      if (funct3 == 1) return (funct7 >> 1) == 0;
      if (funct3 == 5) return (funct7 >> 1) == 0 || (funct7 >> 1) == 0x10;
      break;
    case 0x1b:  // OP-IMM-32
      if (funct3 == 1) return funct7 == 0;
      if (funct3 == 5) return funct7 == 0 || funct7 == 0x20;
      break;
    case 0x33:  // OP and Zicond
      if (funct7 == 7) return funct3 == 5 || funct3 == 7;
      [[fallthrough]];
    case 0x3b:  // OP-32
      return funct7 == 0 || funct7 == 1 ||
             (funct7 == 0x20 && (funct3 == 0 || funct3 == 5));
    case 0x2f:  // AMO.W / AMO.D
      return funct3 == 2 || funct3 == 3;
    case 0x67:
      return funct3 == 0;
    case 0x73:
      return word == 0x73;  // ECALL; CSR instructions are handled separately.
    case 0x2b:
      switch (inst.type()) {
        case FSA_PRI_RESET:
          return word == 0x0200002b;
        case FSA_PRI_LOWER_N:
          return (word & 0xfc0fffff) == 0x302b;
        case FSA_PRI_RAISE_N:
          return (word & 0xfc0fffff) == 0x502b;
        case FSA_BAR:
          return word == 0x102b || word == 0x10102b;
        default:
          return false;
      }
    case 0x0b:  // Graphics unit
    case 0x07:  // LOAD-FP
    case 0x27:  // STORE-FP
      return false;
    case 0x53:
      switch (funct7 & ~1u) {
        case 0x70:
          return rs2 == 0 && funct3 == 1;  // FCLASS
        case 0x78:
          return false;  // FMV to an FP register.
        case 0x14:
          return funct3 <= 1;  // FMIN, FMAX
        case 0x2c:
          if (rs2 != 0) return false;
          break;  // FSQRT
        case 0x20:
          if (rs2 != (1u - (funct7 & 1))) return false;
          break;
      }
      [[fallthrough]];
    case 0x43:
    case 0x47:
    case 0x4b:
    case 0x4f:
      return funct3 != 5 && funct3 != 6;
  }
  return true;
}
