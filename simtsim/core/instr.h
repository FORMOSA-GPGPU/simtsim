#pragma once
#include <cstdint>

#include "riscv_defs.h"

class RVInstr {
 public:
  uint8_t rs1() const;
  uint8_t rs2() const;
  uint8_t rs3() const;
  uint8_t rd() const;
  CSRField csr() const;
  uint32_t inst() const;
  uint64_t uimm() const;
  int64_t simm() const;
  InstrType type() const;
  uint8_t rm() const;

  void set_type(InstrType t);
  void set_rs1(uint8_t rs1);
  void set_rs2(uint8_t rs2);
  void set_rs3(uint8_t rs3);
  void set_csr(CSRField csr);
  void set_rd(uint8_t rd);
  void set_inst(uint32_t inst);
  void set_uimm(uint64_t u_imm);
  void set_simm(int64_t s_imm);
  void set_rm(uint8_t rm);

 private:
  uint8_t rs1_;
  uint8_t rs2_;
  uint8_t rs3_;
  uint8_t rd_;
  uint8_t rm_;
  CSRField csr_;
  uint32_t inst_;
  union {
    uint64_t uimm_;
    int64_t simm_;
  };
  InstrType type_;
};
