#include "instr.h"

#include "riscv_defs.h"

uint8_t RVInstr::rs1() const { return rs1_; }
uint8_t RVInstr::rs2() const { return rs2_; }
uint8_t RVInstr::rs3() const { return rs3_; }
uint8_t RVInstr::rd() const { return rd_; }
CSRField RVInstr::csr() const { return csr_; }
uint32_t RVInstr::inst() const { return inst_; }
uint64_t RVInstr::uimm() const { return uimm_; }
int64_t RVInstr::simm() const { return simm_; }
InstrType RVInstr::type() const { return type_; }
uint8_t RVInstr::rm() const { return rm_; }

void RVInstr::set_type(InstrType t) { type_ = t; }
void RVInstr::set_rs1(uint8_t rs1) { rs1_ = rs1; }
void RVInstr::set_rs2(uint8_t rs2) { rs2_ = rs2; }
void RVInstr::set_rs3(uint8_t rs3) { rs3_ = rs3; }
void RVInstr::set_rd(uint8_t rd) { rd_ = rd; }
void RVInstr::set_csr(CSRField csr) { csr_ = csr; }
void RVInstr::set_inst(uint32_t inst) { inst_ = inst; }
void RVInstr::set_uimm(uint64_t uimm) { uimm_ = uimm; }
void RVInstr::set_simm(int64_t simm) { simm_ = simm; }
void RVInstr::set_rm(uint8_t rm) { rm_ = rm; }
