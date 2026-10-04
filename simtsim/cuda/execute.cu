#include <cstdio>

#include "execute.cuh"
#include "gfx/types.h"
#include "instr.cuh"
#include "thread_context.h"

#define F32_SIGN 0x80000000
#define F64_SIGN UINT64_C(0x8000000000000000)

namespace cuda {

__device__ __forceinline__ ExecResult exec_lui(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t imm = instr.u_imm();
  t.gpr[instr.rd()] = imm;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_auipc(ThreadContext &t,
                                                 const RVInstr &instr) {
  int64_t imm = instr.u_imm();
  t.gpr[instr.rd()] = t.pc + imm;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_jal(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.pc + 4;
  t.pc += instr.j_imm();
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_jalr(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t tmp = t.pc;
  t.pc = (t.gpr[instr.rs1()] + instr.i_imm()) & ~1ULL;
  t.gpr[instr.rd()] = tmp + 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_beq(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  t.pc = t.pc + (rs1 == rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_bne(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  t.pc = t.pc + (rs1 != rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_blt(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  int64_t rs2 = static_cast<int64_t>(t.gpr[instr.rs2()]);
  t.pc = t.pc + (rs1 < rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_bge(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  int64_t rs2 = static_cast<int64_t>(t.gpr[instr.rs2()]);
  t.pc = t.pc + (rs1 >= rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_bltu(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  t.pc = t.pc + (rs1 < rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_bgeu(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  t.pc = t.pc + (rs1 >= rs2 ? instr.b_imm() : 4);
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_addi(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] + instr.i_imm();
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_slti(ThreadContext &t,
                                                const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = rs1 < instr.i_imm() ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sltiu(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint64_t imm = static_cast<uint64_t>(instr.i_imm());
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] < imm ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_xori(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t imm = static_cast<uint64_t>(instr.i_imm());
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] ^ imm;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_ori(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t imm = static_cast<uint64_t>(instr.i_imm());
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] | imm;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_andi(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t imm = static_cast<uint64_t>(instr.i_imm());
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] & imm;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_slli(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] << (instr.i_imm() & 0x3F);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_srli(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] >> (instr.i_imm() & 0x3F);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_srai(ThreadContext &t,
                                                const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = rs1 >> (instr.i_imm() & 0x3F);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_addiw(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint64_t imm = static_cast<uint64_t>(instr.i_imm());
  t.gpr[instr.rd()] =
      static_cast<int64_t>(static_cast<int32_t>(t.gpr[instr.rs1()] + imm));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_slliw(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] =
      static_cast<int64_t>(static_cast<int32_t>(rs1 << (instr.i_imm() & 0x1F)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_srliw(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] =
      static_cast<int64_t>(static_cast<int32_t>(rs1 >> (instr.i_imm() & 0x1F)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sraiw(ThreadContext &t,
                                                 const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(rs1 >> (instr.i_imm() & 0x1F));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_add(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] + t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sub(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] - t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sll(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] << (t.gpr[instr.rs2()] & 0x3F);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_slt(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  int64_t rs2 = static_cast<int64_t>(t.gpr[instr.rs2()]);
  t.gpr[instr.rd()] = rs1 < rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sltu(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] < t.gpr[instr.rs2()] ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_xor(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] ^ t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_srl(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] >> (t.gpr[instr.rs2()] & 0x3F);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sra(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = static_cast<uint64_t>(rs1 >> (t.gpr[instr.rs2()] & 0x3F));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_or(ThreadContext &t,
                                              const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] | t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_and(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] & t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_addw(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(t.gpr[instr.rs1()] + t.gpr[instr.rs2()]));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_subw(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(t.gpr[instr.rs1()] - t.gpr[instr.rs2()]));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sllw(ThreadContext &t,
                                                const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(rs1 << (t.gpr[instr.rs2()] & 0x1F)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_srlw(ThreadContext &t,
                                                const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(rs1 >> (t.gpr[instr.rs2()] & 0x1F)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sraw(ThreadContext &t,
                                                const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(rs1 >> (t.gpr[instr.rs2()] & 0x1F));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_mul(ThreadContext &t,
                                               const RVInstr &instr) {
  t.gpr[instr.rd()] = t.gpr[instr.rs1()] * t.gpr[instr.rs2()];
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_mulh(ThreadContext &t,
                                                const RVInstr &instr) {
  t.gpr[instr.rd()] = __mul64hi(t.gpr[instr.rs1()], (t.gpr[instr.rs2()]));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_mulhu(ThreadContext &t,
                                                 const RVInstr &instr) {
  t.gpr[instr.rd()] = __umul64hi(t.gpr[instr.rs1()], t.gpr[instr.rs2()]);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_mulhsu(ThreadContext &t,
                                                  const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  uint64_t hi = __umul64hi(rs1, rs2);
  if (static_cast<int64_t>(rs1) < 0) {
    hi -= rs2;
  }
  t.gpr[instr.rd()] = hi;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_div(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  int64_t rs2 = static_cast<int64_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = -1ULL;
  } else {
    t.gpr[instr.rd()] = rs1 / rs2;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_divu(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  if (rs2 == 0) {
    t.gpr[instr.rd()] = -1ULL;
  } else {
    t.gpr[instr.rd()] = rs1 / rs2;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_rem(ThreadContext &t,
                                               const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  int64_t rs2 = static_cast<int64_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = rs1;
  } else {
    t.gpr[instr.rd()] = rs1 % rs2;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_remu(ThreadContext &t,
                                                const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  if (rs2 == 0) {
    t.gpr[instr.rd()] = rs1;
  } else {
    t.gpr[instr.rd()] = rs1 % rs2;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_mulw(ThreadContext &t,
                                                const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  int32_t rs2 = static_cast<int32_t>(t.gpr[instr.rs2()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(rs1 * rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_divw(ThreadContext &t,
                                                const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  int32_t rs2 = static_cast<int32_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = -1ULL;
  } else {
    t.gpr[instr.rd()] = static_cast<int64_t>(rs1 / rs2);
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_divuw(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  uint32_t rs2 = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = 0xFFFFFFFFULL;
  } else {
    t.gpr[instr.rd()] = static_cast<uint64_t>(rs1 / rs2);
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_remw(ThreadContext &t,
                                                const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  int32_t rs2 = static_cast<int32_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = static_cast<int64_t>(rs1);
  } else {
    t.gpr[instr.rd()] = static_cast<int64_t>(rs1 % rs2);
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_remuw(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  uint32_t rs2 = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  if (rs2 == 0) {
    t.gpr[instr.rd()] = static_cast<uint64_t>(rs1);
  } else {
    t.gpr[instr.rd()] = static_cast<uint64_t>(rs1 % rs2);
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ CSRField csr2enum(uint16_t val) {
  switch (val) {
    case 0x340:
      return MSCRATCH;
    case 0xF14:
      return MHARTID;
    case 0xFD0:
      return XLANEID;
    default:
      return CSR_UNDEF;
  }
}

__device__ __forceinline__ ExecResult exec_csrxx(ThreadContext &t,
                                                 const RVInstr &instr) {
  uint64_t csr_val;
  CSRField type = csr2enum(instr.csr());
  if (type < CSRFIELD_WARP_END) {
    switch (type) {
      case MSCRATCH:
        csr_val = t.mscratch;
        break;
      default:
        csr_val = static_cast<uint64_t>(-1ULL);
        break;
    }
  } else {
    csr_val = t.mhartid;
  }
  t.gpr[instr.rd()] = csr_val;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_csrrw(ThreadContext &t,
                                                 const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_csrrs(ThreadContext &t,
                                                 const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_csrrc(ThreadContext &t,
                                                 const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_csrrwi(ThreadContext &t,
                                                  const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_csrrsi(ThreadContext &t,
                                                  const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_csrrci(ThreadContext &t,
                                                  const RVInstr &instr) {
  return exec_csrxx(t, instr);
}

__device__ __forceinline__ ExecResult exec_lb(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  int8_t res = *t.dev_ptr<int8_t>(addr);
  t.gpr[instr.rd()] = static_cast<int64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_lh(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  int16_t res = *t.dev_ptr<int16_t>(addr);
  t.gpr[instr.rd()] = static_cast<int64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_lw(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  int32_t res = *t.dev_ptr<int32_t>(addr);
  t.gpr[instr.rd()] = static_cast<int64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_lbu(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  t.gpr[instr.rd()] = *t.dev_ptr<uint8_t>(addr);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_lhu(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  t.gpr[instr.rd()] = *t.dev_ptr<uint16_t>(addr);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_lwu(ThreadContext &t,
                                               const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  t.gpr[instr.rd()] = *t.dev_ptr<uint32_t>(addr);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_ld(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.i_imm();
  uint64_t res = *t.dev_ptr<uint64_t>(addr);
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sb(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.s_imm();
  uint8_t data = static_cast<uint8_t>(t.gpr[instr.rs2()]);
  *t.dev_ptr<uint8_t>(addr) = data;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sh(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.s_imm();
  uint16_t data = static_cast<uint16_t>(t.gpr[instr.rs2()]);
  *t.dev_ptr<uint16_t>(addr) = data;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sw(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.s_imm();
  uint32_t data = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  *t.dev_ptr<uint32_t>(addr) = data;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_sd(ThreadContext &t,
                                              const RVInstr &instr) {
  uint64_t addr = t.gpr[instr.rs1()] + instr.s_imm();
  uint64_t data = t.gpr[instr.rs2()];
  *t.dev_ptr<uint64_t>(addr) = data;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_ecall(ThreadContext &t,
                                                 const RVInstr &instr) {
  return ExecResult::EXCEPTIONED;
}

/**
 * RISC-V to CUDA Rounding Mode Mapping
 * | RISC-V rm | Mnemonic | CUDA Suffix |
 * |-----------|----------|-------------|
 * | 000       | RNE      | _rn         |
 * | 001       | RTZ      | _rz         |
 * | 010       | RDN      | _rd         |
 * | 011       | RUP      | _ru         |
 */

template <typename T, typename RN, typename RZ, typename RD, typename RU,
          typename... Args>
__device__ __forceinline__ T riscv_fp_round(int rm, RN rn, RZ rz, RD rd, RU ru,
                                            Args... args) {
  switch (rm) {
    case 0b001:
      return rz(args...);
    case 0b010:
      return rd(args...);
    case 0b011:
      return ru(args...);
    case 0b000:
    default:
      return rn(args...);
  }
}

#define RV_ROUND(op, rm, ...)                         \
  riscv_fp_round<decltype(__##op##_rn(__VA_ARGS__))>( \
      rm, __##op##_rn, __##op##_rz, __##op##_rd, __##op##_ru, __VA_ARGS__)

__device__ __forceinline__ ExecResult exec_fmadd_s(ThreadContext &t,
                                                   const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  float rs3 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __float_as_uint(RV_ROUND(fmaf, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmsub_s(ThreadContext &t,
                                                   const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  float rs3 = -__int_as_float(static_cast<uint32_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __float_as_uint(RV_ROUND(fmaf, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fnmadd_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = -__int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  float rs3 = -__int_as_float(static_cast<uint32_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __float_as_uint(RV_ROUND(fmaf, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fnmsub_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  float rs1 = -__int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  float rs3 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __float_as_uint(RV_ROUND(fmaf, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fadd_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = __float_as_uint(RV_ROUND(fadd, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsub_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = __float_as_uint(RV_ROUND(fsub, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmul_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = __float_as_uint(RV_ROUND(fmul, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fdiv_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = __float_as_uint(RV_ROUND(fdiv, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsqrt_s(ThreadContext &t,
                                                   const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  t.gpr[instr.rd()] = __float_as_uint(RV_ROUND(fsqrt, instr.rm(), rs1));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnj_s(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint32_t sign = t.gpr[instr.rs2()] & F32_SIGN;
  t.gpr[instr.rd()] = sign | (t.gpr[instr.rs1()] & ~F32_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnjn_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint32_t sign = ~t.gpr[instr.rs2()] & F32_SIGN;
  t.gpr[instr.rd()] = sign | (t.gpr[instr.rs1()] & ~F32_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnjx_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint32_t sign1 = t.gpr[instr.rs1()] & F32_SIGN;
  uint32_t sign2 = t.gpr[instr.rs2()] & F32_SIGN;
  t.gpr[instr.rd()] = (sign1 ^ sign2) | (t.gpr[instr.rs1()] & ~F32_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmin_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  uint32_t res = __float_as_uint(fminf(rs1, rs2));
  if (rs1 == rs2) {
    res = static_cast<uint32_t>(t.gpr[instr.rs1()]) |
          static_cast<uint32_t>(t.gpr[instr.rs2()]);
  }
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmax_s(ThreadContext &t,
                                                  const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  uint32_t res = __float_as_uint(fmaxf(rs1, rs2));
  if (rs1 == rs2) {
    res = static_cast<uint32_t>(t.gpr[instr.rs1()]) &
          static_cast<uint32_t>(t.gpr[instr.rs2()]);
  }
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_feq_s(ThreadContext &t,
                                                 const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 == rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_flt_s(ThreadContext &t,
                                                 const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 < rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fle_s(ThreadContext &t,
                                                 const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  float rs2 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 <= rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_w_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  int32_t res = RV_ROUND(float2int, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<int64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_wu_s(ThreadContext &t,
                                                     const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  uint32_t res = RV_ROUND(float2uint, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_s_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  int rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  float res = RV_ROUND(int2float, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(__float_as_uint(res));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_s_wu(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  float res = RV_ROUND(uint2float, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(__float_as_uint(res));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fclass_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  /* f32 layout: sign[31] | exp[30:23] | frac[22:0] */
  uint32_t bits = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  bool neg = bits >> 31;
  uint32_t exp = (bits >> 23) & 0xFF;
  uint32_t frac = bits & 0x7FFFFF;
  bool inf_or_nan = exp == 0xFF;
  bool sub_or_zero = exp == 0;
  bool frac_zero = frac == 0;
  bool is_nan = inf_or_nan && !frac_zero;
  bool quiet = frac >> 22;
  bool is_snan = is_nan && !quiet;

  uint64_t res = 0;
  /* bit 0: -inf */
  if (neg && inf_or_nan && frac_zero) {
    res |= (1 << 0);
  }
  /* bit 1: -normal */
  if (neg && !inf_or_nan && !sub_or_zero) {
    res |= (1 << 1);
  }
  /* bit 2: -subnormal */
  if (neg && sub_or_zero && !frac_zero) {
    res |= (1 << 2);
  }
  /* bit 3: -0 */
  if (neg && sub_or_zero && frac_zero) {
    res |= (1 << 3);
  }
  /* bit 4: +0 */
  if (!neg && sub_or_zero && frac_zero) {
    res |= (1 << 4);
  }
  /* bit 5: +subnormal */
  if (!neg && sub_or_zero && !frac_zero) {
    res |= (1 << 5);
  }
  /* bit 6: +normal */
  if (!neg && !inf_or_nan && !sub_or_zero) {
    res |= (1 << 6);
  }
  /* bit 7: +inf */
  if (!neg && inf_or_nan && frac_zero) {
    res |= (1 << 7);
  }
  /* bit 8: signaling NaN */
  if (is_snan) {
    res |= (1 << 8);
  }
  /* bit 9: quiet NaN */
  if (is_nan && !is_snan) {
    res |= (1 << 9);
  }

  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_l_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  int64_t res = static_cast<int64_t>(RV_ROUND(float2ll, instr.rm(), rs1));
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_lu_s(ThreadContext &t,
                                                     const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  t.gpr[instr.rd()] = RV_ROUND(float2ull, instr.rm(), rs1);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_s_l(ThreadContext &t,
                                                    const RVInstr &instr) {
  long long rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  float res = RV_ROUND(ll2float, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(__float_as_uint(res));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_s_lu(ThreadContext &t,
                                                     const RVInstr &instr) {
  unsigned long long rs1 = t.gpr[instr.rs1()];
  float res = RV_ROUND(ull2float, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(__float_as_uint(res));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmadd_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  double rs3 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(fma, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmsub_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  double rs3 = -__longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(fma, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fnmadd_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = -__longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  double rs3 = -__longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(fma, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fnmsub_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  double rs1 = -__longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  double rs3 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs3()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(fma, instr.rm(), rs1, rs2, rs3));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fadd_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(dadd, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsub_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(dsub, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmul_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(dmul, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fdiv_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] =
      __double_as_longlong(RV_ROUND(ddiv, instr.rm(), rs1, rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsqrt_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  t.gpr[instr.rd()] = __double_as_longlong(RV_ROUND(dsqrt, instr.rm(), rs1));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnj_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint64_t sign = t.gpr[instr.rs2()] & F64_SIGN;
  t.gpr[instr.rd()] = sign | (t.gpr[instr.rs1()] & ~F64_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnjn_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t sign = ~t.gpr[instr.rs2()] & F64_SIGN;
  t.gpr[instr.rd()] = sign | (t.gpr[instr.rs1()] & ~F64_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsgnjx_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t sign1 = t.gpr[instr.rs1()] & F64_SIGN;
  uint64_t sign2 = t.gpr[instr.rs2()] & F64_SIGN;
  t.gpr[instr.rd()] = (sign1 ^ sign2) | (t.gpr[instr.rs1()] & ~F64_SIGN);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmin_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  uint64_t res =
      static_cast<uint64_t>(__double_as_longlong(fmin(rs1, rs2)));
  if (rs1 == rs2) {
    res = t.gpr[instr.rs1()] | t.gpr[instr.rs2()];
  }
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fmax_d(ThreadContext &t,
                                                  const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  uint64_t res =
      static_cast<uint64_t>(__double_as_longlong(fmax(rs1, rs2)));
  if (rs1 == rs2) {
    res = t.gpr[instr.rs1()] & t.gpr[instr.rs2()];
  }
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_s_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  float res = RV_ROUND(double2float, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(__float_as_uint(res));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_d_s(ThreadContext &t,
                                                    const RVInstr &instr) {
  float rs1 = __int_as_float(static_cast<uint32_t>(t.gpr[instr.rs1()]));
  t.gpr[instr.rd()] = __double_as_longlong(static_cast<double>(rs1));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_feq_d(ThreadContext &t,
                                                 const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 == rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_flt_d(ThreadContext &t,
                                                 const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 < rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fle_d(ThreadContext &t,
                                                 const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  double rs2 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs2()]));
  t.gpr[instr.rd()] = rs1 <= rs2 ? 1 : 0;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fclass_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  /* f64 layout: sign[63] | exp[62:52] | frac[51:0] */
  uint64_t bits = t.gpr[instr.rs1()];
  bool neg = bits >> 63;
  uint64_t exp = (bits >> 52) & 0x7FF;
  uint64_t frac = bits & UINT64_C(0x000FFFFFFFFFFFFF);
  bool inf_or_nan = exp == 0x7FF;
  bool sub_or_zero = exp == 0;
  bool frac_zero = frac == 0;
  bool is_nan = inf_or_nan && !frac_zero;
  bool quiet = frac >> 51;
  bool is_snan = is_nan && !quiet;

  uint64_t res = 0;
  /* bit 0: -inf */
  if (neg && inf_or_nan && frac_zero) {
    res |= (1 << 0);
  }
  /* bit 1: -normal */
  if (neg && !inf_or_nan && !sub_or_zero) {
    res |= (1 << 1);
  }
  /* bit 2: -subnormal */
  if (neg && sub_or_zero && !frac_zero) {
    res |= (1 << 2);
  }
  /* bit 3: -0 */
  if (neg && sub_or_zero && frac_zero) {
    res |= (1 << 3);
  }
  /* bit 4: +0 */
  if (!neg && sub_or_zero && frac_zero) {
    res |= (1 << 4);
  }
  /* bit 5: +subnormal */
  if (!neg && sub_or_zero && !frac_zero) {
    res |= (1 << 5);
  }
  /* bit 6: +normal */
  if (!neg && !inf_or_nan && !sub_or_zero) {
    res |= (1 << 6);
  }
  /* bit 7: +inf */
  if (!neg && inf_or_nan && frac_zero) {
    res |= (1 << 7);
  }
  /* bit 8: signaling NaN */
  if (is_snan) {
    res |= (1 << 8);
  }
  /* bit 9: quiet NaN */
  if (is_nan && !is_snan) {
    res |= (1 << 9);
  }

  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_w_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  int32_t res = RV_ROUND(double2int, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<int64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_wu_d(ThreadContext &t,
                                                     const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  uint32_t res = RV_ROUND(double2uint, instr.rm(), rs1);
  t.gpr[instr.rd()] = static_cast<uint64_t>(res);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_d_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  int32_t rs1 = static_cast<int32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = __double_as_longlong(static_cast<double>(rs1));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_d_wu(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint32_t rs1 = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = __double_as_longlong(static_cast<double>(rs1));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_l_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  int64_t res = static_cast<int64_t>(RV_ROUND(double2ll, instr.rm(), rs1));
  t.gpr[instr.rd()] = res;
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_lu_d(ThreadContext &t,
                                                     const RVInstr &instr) {
  double rs1 = __longlong_as_double(static_cast<int64_t>(t.gpr[instr.rs1()]));
  t.gpr[instr.rd()] = RV_ROUND(double2ull, instr.rm(), rs1);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_d_l(ThreadContext &t,
                                                    const RVInstr &instr) {
  int64_t rs1 = static_cast<int64_t>(t.gpr[instr.rs1()]);
  t.gpr[instr.rd()] = __double_as_longlong(
      RV_ROUND(ll2double, instr.rm(), static_cast<long long>(rs1)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fcvt_d_lu(ThreadContext &t,
                                                     const RVInstr &instr) {
  t.gpr[instr.rd()] = __double_as_longlong(
      RV_ROUND(ull2double, instr.rm(),
               static_cast<unsigned long long>(t.gpr[instr.rs1()])));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_czero_eqz(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  if (rs2 == 0) {
    t.gpr[instr.rd()] = 0;
  } else {
    t.gpr[instr.rd()] = rs1;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_czero_neq(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint64_t rs2 = t.gpr[instr.rs2()];
  if (rs2 != 0) {
    t.gpr[instr.rd()] = 0;
  } else {
    t.gpr[instr.rd()] = rs1;
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoswap_w(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicExch(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoadd_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicAdd(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoxor_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicXor(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoand_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicAnd(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoor_w(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicOr(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomin_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicMin(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomax_w(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  int32_t rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] =
      static_cast<int64_t>(atomicMax(t.dev_ptr<int32_t>(rs1), rs2));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amominu_w(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint32_t rs2 = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(atomicMin(t.dev_ptr<uint32_t>(rs1), rs2)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomaxu_w(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  uint32_t rs2 = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  t.gpr[instr.rd()] = static_cast<int64_t>(
      static_cast<int32_t>(atomicMax(t.dev_ptr<uint32_t>(rs1), rs2)));
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoswap_d(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicExch(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoadd_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicAdd(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoxor_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicXor(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoand_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicAnd(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amoor_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicOr(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomin_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicMin(t.dev_ptr<long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomax_d(ThreadContext &t,
                                                    const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicMax(t.dev_ptr<long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amominu_d(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicMin(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_amomaxu_d(ThreadContext &t,
                                                     const RVInstr &instr) {
  uint64_t rs1 = t.gpr[instr.rs1()];
  unsigned long long rs2 = t.gpr[instr.rs2()];
  t.gpr[instr.rd()] = atomicMax(t.dev_ptr<unsigned long long>(rs1), rs2);
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsa_bar(ThreadContext &t,
                                                   const RVInstr &instr) {
  /* Sync threads within a block */
  __syncthreads();
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult
exec_fsa_pri_raise_n(ThreadContext &t, const RVInstr &instr) {
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult
exec_fsa_pri_lower_n(ThreadContext &t, const RVInstr &instr) {
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_fsa_pri_reset(ThreadContext &t,
                                                         const RVInstr &instr) {
  t.pc += 4;
  return ExecResult::NORMAL;
}

/* Alpha blend src over dst. Ported from gfx::RenderOutputSim::blend_color */
__device__ __forceinline__ uint32_t gfx_blend_color(uint32_t src,
                                                    uint32_t dst) {
  uint32_t src_alpha = src >> 24;
  uint32_t dst_factor = 255 - src_alpha;
  uint32_t result = 0xff000000;
  for (int shift = 0; shift < 24; shift += 8) {
    uint32_t src_channel = (src >> shift) & 0xff;
    uint32_t dst_channel = (dst >> shift) & 0xff;
    uint32_t channel =
        (src_channel * src_alpha + dst_channel * dst_factor + 127) / 255;
    result |= channel << shift;
  }
  return result;
}

/* Graphics ROP: depth test, optional blend, write the tile (gfx::RenderOutputSim
   ::submit). Quad threads target distinct pixels, so no atomics are needed. */
__device__ __forceinline__ ExecResult exec_gfx_rop(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint32_t pos = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  uint32_t depth = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  uint32_t color = static_cast<uint32_t>(t.gpr[instr.rs3()]);

  uint32_t x = (pos >> 16) & 0xffff;
  uint32_t y = pos & 0xffff;

  if (t.gfx_packed_base != 0) {
    /* cuda_full packed framebuffer (depth in the high 32 bits, color in the
       low). */
    uint64_t pix = static_cast<uint64_t>(y) * 640 + x;
    unsigned long long *fb_ptr = t.dev_ptr<unsigned long long>(
        t.gfx_packed_base + pix * sizeof(uint64_t));
    if (t.gfx_rop_atomic) {
      /* One-launch opaque path: a 64-bit atomicMin keeps the nearest fragment's
         color, making the per-pixel result order-independent. */
      unsigned long long packed =
          (static_cast<unsigned long long>(depth) << 32) | color;
      atomicMin(fb_ptr, packed);
      t.pc += 4;
      return ExecResult::NORMAL;
    }
    /* Per-primitive serialized path (blend / no depth test): non-atomic
       read-modify-write of the 64-bit packed pixel. */
    gfx::GfxFSInfo *pinfo = t.dev_ptr<gfx::GfxFSInfo>(t.mscratch);
    gfx::GfxState *pstate = t.dev_ptr<gfx::GfxState>(pinfo->gfx_state_addr);
    bool depth_test = pstate->depth_test_enable != 0;
    bool blend = pstate->blend_enable != 0;
    uint64_t fb_val = *fb_ptr;
    float fb_depth =
        __uint_as_float(static_cast<uint32_t>((fb_val >> 32) & 0xffffffff));
    float fdepth = __uint_as_float(depth);
    if (depth_test && fdepth >= fb_depth) {
      t.pc += 4;
      return ExecResult::NORMAL;
    }
    uint32_t output_color =
        blend ? gfx_blend_color(color, static_cast<uint32_t>(fb_val)) : color;
    uint32_t output_depth = depth_test ? __float_as_uint(fdepth)
                                       : static_cast<uint32_t>(fb_val >> 32);
    *fb_ptr = (static_cast<uint64_t>(output_depth) << 32) | output_color;
    t.pc += 4;
    return ExecResult::NORMAL;
  }

  gfx::GfxFSInfo *info = t.dev_ptr<gfx::GfxFSInfo>(t.mscratch);
  gfx::GfxState *state = t.dev_ptr<gfx::GfxState>(info->gfx_state_addr);
  bool depth_test = state->depth_test_enable != 0;
  bool blend = state->blend_enable != 0;

  uint64_t tile_pix_id = static_cast<uint64_t>(y % 32) * 32 + (x % 32);
  uint64_t *fb_ptr = t.dev_ptr<uint64_t>(t.gfx_internal_fb_base +
                                         tile_pix_id * sizeof(uint64_t));
  uint64_t fb_val = *fb_ptr;
  float fb_depth =
      __uint_as_float(static_cast<uint32_t>((fb_val >> 32) & 0xffffffff));
  float fdepth = __uint_as_float(depth);
  if (depth_test && fdepth >= fb_depth) {
    t.pc += 4;
    return ExecResult::NORMAL;
  }
  uint32_t output_color =
      blend ? gfx_blend_color(color, static_cast<uint32_t>(fb_val)) : color;
  uint32_t output_depth = depth_test ? __float_as_uint(fdepth)
                                     : static_cast<uint32_t>(fb_val >> 32);
  *fb_ptr = (static_cast<uint64_t>(output_depth) << 32) | output_color;
  t.pc += 4;
  return ExecResult::NORMAL;
}

/* Texture coordinate wrapping. Ported from gfx::TextureSim::wrap_helper */
__device__ __forceinline__ float gfx_tex_wrap(gfx::GfxTexWrap mode, float val) {
  switch (mode) {
    case gfx::GfxTexWrap::GFX_WRAP_REPEAT:
      return val - floorf(val);
    case gfx::GfxTexWrap::GFX_WRAP_CLAMP_TO_EDGE:
      return fmaxf(0.0f, fminf(1.0f, val));
    case gfx::GfxTexWrap::GFX_WRAP_MIRRORED_REPEAT: {
      float a = fabsf(val);
      int integer = static_cast<int>(a);
      float frac = a - floorf(a);
      return integer % 2 == 0 ? frac : (1.0f - frac);
    }
    case gfx::GfxTexWrap::GFX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return fmaxf(0.0f, fminf(1.0f, fabsf(val)));
    default:
      return 0.0f;
  }
}

/* Texture sample (RGBA8, nearest). Ported from gfx::TextureSim::tex_sample */
__device__ __forceinline__ ExecResult exec_gfx_tex(ThreadContext &t,
                                                   const RVInstr &instr) {
  uint32_t u = static_cast<uint32_t>(t.gpr[instr.rs1()]);
  uint32_t v = static_cast<uint32_t>(t.gpr[instr.rs2()]);
  uint8_t tex_id = instr.rm();

  gfx::GfxFSInfo *info = t.dev_ptr<gfx::GfxFSInfo>(t.mscratch);
  gfx::GfxState *state = t.dev_ptr<gfx::GfxState>(info->gfx_state_addr);
  gfx::TexState *ts = &state->tex_state[tex_id];

  float f_u = __uint_as_float(u);
  float f_v = __uint_as_float(v);
  float wrapped_u = gfx_tex_wrap(ts->wrap_u, f_u);
  float wrapped_v = gfx_tex_wrap(ts->wrap_v, f_v);
  uint32_t mapped_u = static_cast<uint32_t>(wrapped_u * ts->width);
  uint32_t mapped_v = static_cast<uint32_t>(wrapped_v * ts->height);
  /* RGBA8 stride 4 */
  uint64_t addr =
      ts->base + (static_cast<uint64_t>(mapped_v) * ts->width + mapped_u) * 4;
  t.gpr[instr.rd()] = *t.dev_ptr<uint32_t>(addr);
  t.pc += 4;
  return ExecResult::NORMAL;
}

/* Quad cross-lane gather for texture derivatives (gfx::EXEC(fsa_swap)): thread i
   reads rs1 of the lane named by its rs2, via a warp shuffle. */
__device__ __forceinline__ ExecResult exec_fsa_swap(ThreadContext &t,
                                                    const RVInstr &instr) {
  unsigned long long my_rs1 = t.gpr[instr.rs1()];
  if (t.gfx_quad_packed) {
    /* Several quads share one warp; confine the shuffle to this quad's lanes.
       Masking to low 2 bits works for a quad-local lane or mhartid neighbor. */
    uint32_t base = t.gfx_quad_lane_base;
    uint32_t target = base + (static_cast<uint32_t>(t.gpr[instr.rs2()]) & 3u);
    t.gpr[instr.rd()] = __shfl_sync(0xFu << base, my_rs1, target);
  } else {
    uint32_t lane = static_cast<uint32_t>(t.gpr[instr.rs2()]);
    t.gpr[instr.rd()] = __shfl_sync(__activemask(), my_rs1, lane);
  }
  t.pc += 4;
  return ExecResult::NORMAL;
}

__device__ __forceinline__ ExecResult exec_ebreak(ThreadContext &t,
                                                  const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_undef(ThreadContext &t,
                                                 const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_flw(ThreadContext &t,
                                               const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fsw(ThreadContext &t,
                                               const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fmv_x_w(ThreadContext &t,
                                                   const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fmv_w_x(ThreadContext &t,
                                                   const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fld(ThreadContext &t,
                                               const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fsd(ThreadContext &t,
                                               const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fmv_x_d(ThreadContext &t,
                                                   const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ __forceinline__ ExecResult exec_fmv_d_x(ThreadContext &t,
                                                   const RVInstr &instr) {
  __trap();
  __builtin_unreachable();
}

__device__ ExecResult exec_instr(ThreadContext &t, const RVInstr &instr) {
  ExecResult res;
  switch (instr.type) {
    case InstrType::LUI:
      res = exec_lui(t, instr);
      break;
    case InstrType::AUIPC:
      res = exec_auipc(t, instr);
      break;
    case InstrType::JAL:
      res = exec_jal(t, instr);
      break;
    case InstrType::JALR:
      res = exec_jalr(t, instr);
      break;
    case InstrType::BEQ:
      res = exec_beq(t, instr);
      break;
    case InstrType::BNE:
      res = exec_bne(t, instr);
      break;
    case InstrType::BLT:
      res = exec_blt(t, instr);
      break;
    case InstrType::BGE:
      res = exec_bge(t, instr);
      break;
    case InstrType::BLTU:
      res = exec_bltu(t, instr);
      break;
    case InstrType::BGEU:
      res = exec_bgeu(t, instr);
      break;
    case InstrType::LB:
      res = exec_lb(t, instr);
      break;
    case InstrType::LH:
      res = exec_lh(t, instr);
      break;
    case InstrType::LW:
      res = exec_lw(t, instr);
      break;
    case InstrType::LBU:
      res = exec_lbu(t, instr);
      break;
    case InstrType::LHU:
      res = exec_lhu(t, instr);
      break;
    case InstrType::SB:
      res = exec_sb(t, instr);
      break;
    case InstrType::SH:
      res = exec_sh(t, instr);
      break;
    case InstrType::SW:
      res = exec_sw(t, instr);
      break;
    case InstrType::ADDI:
      res = exec_addi(t, instr);
      break;
    case InstrType::SLTI:
      res = exec_slti(t, instr);
      break;
    case InstrType::SLTIU:
      res = exec_sltiu(t, instr);
      break;
    case InstrType::XORI:
      res = exec_xori(t, instr);
      break;
    case InstrType::ORI:
      res = exec_ori(t, instr);
      break;
    case InstrType::ANDI:
      res = exec_andi(t, instr);
      break;
    case InstrType::SLLI:
      res = exec_slli(t, instr);
      break;
    case InstrType::SRLI:
      res = exec_srli(t, instr);
      break;
    case InstrType::SRAI:
      res = exec_srai(t, instr);
      break;
    case InstrType::ADD:
      res = exec_add(t, instr);
      break;
    case InstrType::SUB:
      res = exec_sub(t, instr);
      break;
    case InstrType::SLL:
      res = exec_sll(t, instr);
      break;
    case InstrType::SLT:
      res = exec_slt(t, instr);
      break;
    case InstrType::SLTU:
      res = exec_sltu(t, instr);
      break;
    case InstrType::XOR:
      res = exec_xor(t, instr);
      break;
    case InstrType::SRL:
      res = exec_srl(t, instr);
      break;
    case InstrType::SRA:
      res = exec_sra(t, instr);
      break;
    case InstrType::OR:
      res = exec_or(t, instr);
      break;
    case InstrType::AND:
      res = exec_and(t, instr);
      break;
    case InstrType::ECALL:
      res = exec_ecall(t, instr);
      break;
    case InstrType::EBREAK:
      res = exec_ebreak(t, instr);
      break;
    case InstrType::CSRRW:
      res = exec_csrrw(t, instr);
      break;
    case InstrType::CSRRS:
      res = exec_csrrs(t, instr);
      break;
    case InstrType::CSRRC:
      res = exec_csrrc(t, instr);
      break;
    case InstrType::CSRRWI:
      res = exec_csrrwi(t, instr);
      break;
    case InstrType::CSRRSI:
      res = exec_csrrsi(t, instr);
      break;
    case InstrType::CSRRCI:
      res = exec_csrrci(t, instr);
      break;
    case InstrType::MUL:
      res = exec_mul(t, instr);
      break;
    case InstrType::MULH:
      res = exec_mulh(t, instr);
      break;
    case InstrType::MULHSU:
      res = exec_mulhsu(t, instr);
      break;
    case InstrType::MULHU:
      res = exec_mulhu(t, instr);
      break;
    case InstrType::DIV:
      res = exec_div(t, instr);
      break;
    case InstrType::DIVU:
      res = exec_divu(t, instr);
      break;
    case InstrType::REM:
      res = exec_rem(t, instr);
      break;
    case InstrType::REMU:
      res = exec_remu(t, instr);
      break;
    case InstrType::LWU:
      res = exec_lwu(t, instr);
      break;
    case InstrType::LD:
      res = exec_ld(t, instr);
      break;
    case InstrType::SD:
      res = exec_sd(t, instr);
      break;
    case InstrType::ADDIW:
      res = exec_addiw(t, instr);
      break;
    case InstrType::SLLIW:
      res = exec_slliw(t, instr);
      break;
    case InstrType::SRLIW:
      res = exec_srliw(t, instr);
      break;
    case InstrType::SRAIW:
      res = exec_sraiw(t, instr);
      break;
    case InstrType::ADDW:
      res = exec_addw(t, instr);
      break;
    case InstrType::SUBW:
      res = exec_subw(t, instr);
      break;
    case InstrType::SLLW:
      res = exec_sllw(t, instr);
      break;
    case InstrType::SRLW:
      res = exec_srlw(t, instr);
      break;
    case InstrType::SRAW:
      res = exec_sraw(t, instr);
      break;
    case InstrType::MULW:
      res = exec_mulw(t, instr);
      break;
    case InstrType::DIVW:
      res = exec_divw(t, instr);
      break;
    case InstrType::DIVUW:
      res = exec_divuw(t, instr);
      break;
    case InstrType::REMW:
      res = exec_remw(t, instr);
      break;
    case InstrType::REMUW:
      res = exec_remuw(t, instr);
      break;
    case InstrType::FLW:
      res = exec_flw(t, instr);
      break;
    case InstrType::FSW:
      res = exec_fsw(t, instr);
      break;
    case InstrType::FMADD_S:
      res = exec_fmadd_s(t, instr);
      break;
    case InstrType::FMSUB_S:
      res = exec_fmsub_s(t, instr);
      break;
    case InstrType::FNMADD_S:
      res = exec_fnmadd_s(t, instr);
      break;
    case InstrType::FNMSUB_S:
      res = exec_fnmsub_s(t, instr);
      break;
    case InstrType::FADD_S:
      res = exec_fadd_s(t, instr);
      break;
    case InstrType::FSUB_S:
      res = exec_fsub_s(t, instr);
      break;
    case InstrType::FMUL_S:
      res = exec_fmul_s(t, instr);
      break;
    case InstrType::FDIV_S:
      res = exec_fdiv_s(t, instr);
      break;
    case InstrType::FSQRT_S:
      res = exec_fsqrt_s(t, instr);
      break;
    case InstrType::FSGNJ_S:
      res = exec_fsgnj_s(t, instr);
      break;
    case InstrType::FSGNJN_S:
      res = exec_fsgnjn_s(t, instr);
      break;
    case InstrType::FSGNJX_S:
      res = exec_fsgnjx_s(t, instr);
      break;
    case InstrType::FMIN_S:
      res = exec_fmin_s(t, instr);
      break;
    case InstrType::FMAX_S:
      res = exec_fmax_s(t, instr);
      break;
    case InstrType::FCVT_W_S:
      res = exec_fcvt_w_s(t, instr);
      break;
    case InstrType::FCVT_WU_S:
      res = exec_fcvt_wu_s(t, instr);
      break;
    case InstrType::FMV_X_W:
      res = exec_fmv_x_w(t, instr);
      break;
    case InstrType::FEQ_S:
      res = exec_feq_s(t, instr);
      break;
    case InstrType::FLT_S:
      res = exec_flt_s(t, instr);
      break;
    case InstrType::FLE_S:
      res = exec_fle_s(t, instr);
      break;
    case InstrType::FCLASS_S:
      res = exec_fclass_s(t, instr);
      break;
    case InstrType::FCVT_S_W:
      res = exec_fcvt_s_w(t, instr);
      break;
    case InstrType::FCVT_S_WU:
      res = exec_fcvt_s_wu(t, instr);
      break;
    case InstrType::FMV_W_X:
      res = exec_fmv_w_x(t, instr);
      break;
    case InstrType::FCVT_L_S:
      res = exec_fcvt_l_s(t, instr);
      break;
    case InstrType::FCVT_LU_S:
      res = exec_fcvt_lu_s(t, instr);
      break;
    case InstrType::FCVT_S_L:
      res = exec_fcvt_s_l(t, instr);
      break;
    case InstrType::FCVT_S_LU:
      res = exec_fcvt_s_lu(t, instr);
      break;
    case InstrType::FLD:
      res = exec_fld(t, instr);
      break;
    case InstrType::FSD:
      res = exec_fsd(t, instr);
      break;
    case InstrType::FMADD_D:
      res = exec_fmadd_d(t, instr);
      break;
    case InstrType::FMSUB_D:
      res = exec_fmsub_d(t, instr);
      break;
    case InstrType::FNMSUB_D:
      res = exec_fnmsub_d(t, instr);
      break;
    case InstrType::FNMADD_D:
      res = exec_fnmadd_d(t, instr);
      break;
    case InstrType::FADD_D:
      res = exec_fadd_d(t, instr);
      break;
    case InstrType::FSUB_D:
      res = exec_fsub_d(t, instr);
      break;
    case InstrType::FMUL_D:
      res = exec_fmul_d(t, instr);
      break;
    case InstrType::FDIV_D:
      res = exec_fdiv_d(t, instr);
      break;
    case InstrType::FSQRT_D:
      res = exec_fsqrt_d(t, instr);
      break;
    case InstrType::FSGNJ_D:
      res = exec_fsgnj_d(t, instr);
      break;
    case InstrType::FSGNJN_D:
      res = exec_fsgnjn_d(t, instr);
      break;
    case InstrType::FSGNJX_D:
      res = exec_fsgnjx_d(t, instr);
      break;
    case InstrType::FMIN_D:
      res = exec_fmin_d(t, instr);
      break;
    case InstrType::FMAX_D:
      res = exec_fmax_d(t, instr);
      break;
    case InstrType::FCVT_S_D:
      res = exec_fcvt_s_d(t, instr);
      break;
    case InstrType::FCVT_D_S:
      res = exec_fcvt_d_s(t, instr);
      break;
    case InstrType::FEQ_D:
      res = exec_feq_d(t, instr);
      break;
    case InstrType::FLT_D:
      res = exec_flt_d(t, instr);
      break;
    case InstrType::FLE_D:
      res = exec_fle_d(t, instr);
      break;
    case InstrType::FCLASS_D:
      res = exec_fclass_d(t, instr);
      break;
    case InstrType::FCVT_W_D:
      res = exec_fcvt_w_d(t, instr);
      break;
    case InstrType::FCVT_WU_D:
      res = exec_fcvt_wu_d(t, instr);
      break;
    case InstrType::FCVT_D_W:
      res = exec_fcvt_d_w(t, instr);
      break;
    case InstrType::FCVT_D_WU:
      res = exec_fcvt_d_wu(t, instr);
      break;
    case InstrType::FCVT_L_D:
      res = exec_fcvt_l_d(t, instr);
      break;
    case InstrType::FCVT_LU_D:
      res = exec_fcvt_lu_d(t, instr);
      break;
    case InstrType::FMV_X_D:
      res = exec_fmv_x_d(t, instr);
      break;
    case InstrType::FCVT_D_L:
      res = exec_fcvt_d_l(t, instr);
      break;
    case InstrType::FCVT_D_LU:
      res = exec_fcvt_d_lu(t, instr);
      break;
    case InstrType::FMV_D_X:
      res = exec_fmv_d_x(t, instr);
      break;
    case InstrType::CZERO_EQZ:
      res = exec_czero_eqz(t, instr);
      break;
    case InstrType::CZERO_NEQ:
      res = exec_czero_neq(t, instr);
      break;
    case InstrType::FSA_PRI_RAISE_N:
      res = exec_fsa_pri_raise_n(t, instr);
      break;
    case InstrType::FSA_PRI_LOWER_N:
      res = exec_fsa_pri_lower_n(t, instr);
      break;
    case InstrType::FSA_PRI_RESET:
      res = exec_fsa_pri_reset(t, instr);
      break;
    case InstrType::FSA_BAR:
      res = exec_fsa_bar(t, instr);
      break;
    case InstrType::GFX_ROP:
      res = exec_gfx_rop(t, instr);
      break;
    case InstrType::GFX_TEX:
      res = exec_gfx_tex(t, instr);
      break;
    case InstrType::FSA_SWAP:
      res = exec_fsa_swap(t, instr);
      break;
    case InstrType::AMOSWAP_W:
      res = exec_amoswap_w(t, instr);
      break;
    case InstrType::AMOADD_W:
      res = exec_amoadd_w(t, instr);
      break;
    case InstrType::AMOXOR_W:
      res = exec_amoxor_w(t, instr);
      break;
    case InstrType::AMOAND_W:
      res = exec_amoand_w(t, instr);
      break;
    case InstrType::AMOOR_W:
      res = exec_amoor_w(t, instr);
      break;
    case InstrType::AMOMIN_W:
      res = exec_amomin_w(t, instr);
      break;
    case InstrType::AMOMAX_W:
      res = exec_amomax_w(t, instr);
      break;
    case InstrType::AMOMINU_W:
      res = exec_amominu_w(t, instr);
      break;
    case InstrType::AMOMAXU_W:
      res = exec_amomaxu_w(t, instr);
      break;
    case InstrType::AMOSWAP_D:
      res = exec_amoswap_d(t, instr);
      break;
    case InstrType::AMOADD_D:
      res = exec_amoadd_d(t, instr);
      break;
    case InstrType::AMOXOR_D:
      res = exec_amoxor_d(t, instr);
      break;
    case InstrType::AMOAND_D:
      res = exec_amoand_d(t, instr);
      break;
    case InstrType::AMOOR_D:
      res = exec_amoor_d(t, instr);
      break;
    case InstrType::AMOMIN_D:
      res = exec_amomin_d(t, instr);
      break;
    case InstrType::AMOMAX_D:
      res = exec_amomax_d(t, instr);
      break;
    case InstrType::AMOMINU_D:
      res = exec_amominu_d(t, instr);
      break;
    case InstrType::AMOMAXU_D:
      res = exec_amomaxu_d(t, instr);
      break;
    default:
      res = exec_undef(t, instr);
      break;
  }
  t.gpr[0] = 0;
  return res;
}

}  // namespace cuda
