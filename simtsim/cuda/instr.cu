#include "instr.cuh"

namespace cuda {

__device__ uint8_t RVInstr::rd() const { return (word & BIT_RD) >> 7; }

__device__ uint8_t RVInstr::rs1() const { return (word & BIT_RS1) >> 15; }

__device__ uint8_t RVInstr::rs2() const { return (word & BIT_RS2) >> 20; }

__device__ uint8_t RVInstr::rs3() const { return (word & BIT_RS3) >> 27; }

__device__ uint8_t RVInstr::rm() const { return (word & BIT_FUNC3) >> 12; }

#define BIT_RANGE(instr, upper, lower) \
  (instr & (((1u << (upper - lower + 1)) - 1) << lower))
#define BIT_SLICE(instr, upper, lower) (BIT_RANGE(instr, upper, lower) >> lower)

__device__ int64_t RVInstr::i_imm() const {
  int64_t imm = BIT_SLICE(word, 31, 20);
  return (imm << 52) >> 52;
}

__device__ int64_t RVInstr::s_imm() const {
  int64_t imm_11_5 = BIT_SLICE(word, 31, 25);
  int64_t imm_4_0 = BIT_SLICE(word, 11, 7);
  int64_t imm = (imm_11_5 << 5) | imm_4_0;
  return (imm << 52) >> 52;
}

__device__ int64_t RVInstr::b_imm() const {
  int64_t bit_12 = BIT_SLICE(word, 31, 31);
  int64_t bit_11 = BIT_SLICE(word, 7, 7);
  int64_t bits_10_5 = BIT_SLICE(word, 30, 25);
  int64_t bits_4_1 = BIT_SLICE(word, 11, 8);
  int64_t imm =
      (bit_12 << 12) | (bit_11 << 11) | (bits_10_5 << 5) | (bits_4_1 << 1);
  return (imm << 51) >> 51;
}

__device__ int64_t RVInstr::u_imm() const {
  int64_t imm = BIT_RANGE(word, 31, 12);
  return (imm << 32) >> 32;
}

__device__ int64_t RVInstr::j_imm() const {
  int64_t bit_20 = BIT_SLICE(word, 31, 31);
  int64_t bits_19_12 = BIT_SLICE(word, 19, 12);
  int64_t bit_11 = BIT_SLICE(word, 20, 20);
  int64_t bits_10_1 = BIT_SLICE(word, 30, 21);
  int64_t imm =
      (bit_20 << 20) | (bits_19_12 << 12) | (bit_11 << 11) | (bits_10_1 << 1);
  return (imm << 43) >> 43;
}

__device__ uint16_t RVInstr::csr() const { return (word & BIT_CSRID_12) >> 20; }

}  // namespace cuda
