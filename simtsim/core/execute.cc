#include "execute.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>

#include "instr.h"
#include "simt.h"

extern "C" {
#include "softfloat.h"
}
#include "softfloat_util.h"

static inline uint8_t softfloat_rm(uint8_t rm) {
  return (rm == 0b111) ? softfloat_round_near_even : rm;
}

#ifdef SIMTSIM_TRACE
static inline void trace_inst(Warp &w, const RVInstr &inst) {
  int lane_count = std::count(w.amask().begin(), w.amask().end(), 1);
  w.trace_instr(get_instr_class(inst), lane_count);
}

static inline void trace_mem(Warp &w, std::array<uint64_t, NUM_THREADS> &addr) {
  int lane_count = std::count(w.amask().begin(), w.amask().end(), 1);

  /* Count unique cache lines touched by active lanes */
  int num_cacheline = 0;
  for (int i = 0; i < NUM_THREADS; i++) {
    if (!w.amask()[i]) {
      continue;
    }
    bool seen = false;
    for (int j = 0; j < i; j++) {
      if (!w.amask()[j]) {
        continue;
      }
      if (trace_cacheline(addr[i]) == trace_cacheline(addr[j])) {
        seen = true;
        break;
      }
    }

    if (!seen) {
      num_cacheline++;
    }
  }
  w.trace_mem(lane_count, num_cacheline);
}
#else
template <typename... Args>
static inline void trace_inst(Args &&...) {}
template <typename... Args>
static inline void trace_mem(Args &&...) {}
#endif

#define EXEC(name) ExecResult exec_##name(Warp &w, const RVInstr &inst)

template <typename Ops>
void for_active_threads(const std::array<uint32_t, NUM_THREADS> &mask, Ops op) {
  for (int i = 0; i < NUM_THREADS; i++) {
    if (mask[i]) {
      op(i);
    }
  }
}

EXEC(undef) {
  w.mcause() = ILLEGAL_INSTRUCTION;
  return {ExecResult::State::EXCEPTIONED};
}

EXEC(lui) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = inst.simm();
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(auipc) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = inst.simm() + w.pc(i);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(jal) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = w.pc(i) + 4;
    w.pc(i) = w.pc(i) + inst.simm();
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(jalr) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t tmp = w.pc(i);
    /* Prevent rs1 and rd conflict */
    w.pc(i) = (w.gpr(i, inst.rs1()) + inst.simm()) & ~1ULL;
    w.gpr(i, inst.rd()) = tmp + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(beq) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val == rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(bne) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val != rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(blt) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val < rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(bge) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val >= rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(bltu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val < rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(bgeu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.pc(i) = w.pc(i) + (rs1_val >= rs2_val ? inst.simm() : 4);
    pc = w.pc(i);
  });
  return {ExecResult::State::DIVERGED};
}

EXEC(lb) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    int64_t res = w.dmem_if()->lb(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(lh) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    int64_t res = w.dmem_if()->lh(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(lw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    int64_t res = w.dmem_if()->lw(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(lbu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint64_t res = w.dmem_if()->lbu(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(lhu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint64_t res = w.dmem_if()->lhu(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(sb) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint8_t data = w.gpr(i, inst.rs2()) & 0xFF;
    w.dmem_if()->sb(addr, data);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(sh) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint16_t data = w.gpr(i, inst.rs2()) & 0xFFFF;
    w.dmem_if()->sh(addr, data);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(sw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint32_t data = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    w.dmem_if()->sw(addr, data);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(addi) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = w.gpr(i, inst.rs1()) + inst.simm();
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(slti) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) =
        !!(static_cast<int64_t>(w.gpr(i, inst.rs1())) < inst.simm());
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sltiu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = !!(w.gpr(i, inst.rs1()) < inst.uimm());
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(xori) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = w.gpr(i, inst.rs1()) ^ inst.uimm();
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(ori) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = w.gpr(i, inst.rs1()) | inst.uimm();
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(andi) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = w.gpr(i, inst.rs1()) & inst.uimm();
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(slli) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t imm = inst.uimm() & 0x3F;
    w.gpr(i, inst.rd()) = rs1_val << imm;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(srli) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t imm = inst.uimm() & 0x3F;
    w.gpr(i, inst.rd()) = rs1_val >> imm;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(srai) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t imm = inst.uimm() & 0x3F;
    w.gpr(i, inst.rd()) = rs1_val >> imm;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(add) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val + rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sub) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val - rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sll) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2()) & 0x3F;
    w.gpr(i, inst.rd()) = rs1_val << rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(slt) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = (rs1_val < rs2_val) ? 1 : 0;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sltu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = (rs1_val < rs2_val) ? 1 : 0;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(xor) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val ^ rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(srl) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2()) & 0x3F;
    w.gpr(i, inst.rd()) = rs1_val >> rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sra) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2()) & 0x3F;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(rs1_val) >> rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(or) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val | rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(and) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val & rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(ecall) {
  trace_inst(w, inst);
  /* Update dmask */
  for_active_threads(w.amask(), [&](int i) {
    w.dmask()[i] = 1;
  });

  /* Check if all threads have done */
  bool ones = true;
  for (auto &d : w.dmask()) {
    ones &= d;
  }
  if (ones) {
    w.mcause() = ECALL_FROM_M;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::DIVERGED};
  }
}

EXEC(ebreak) {
  trace_inst(w, inst);
  /* Not implemented */
  return {ExecResult::State::UNIMPL};
}

/* csr instructions write to csr for per-thread csr only */
EXEC(csrrw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });

  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(csrrs) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(csrrc) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(csrrwi) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(csrrsi) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(csrrci) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  bool excp = false;
  if (inst.csr() < CSRFIELD_CORE_END) {
    /* Read parent core csr field */
  } else if (inst.csr() < CSRFIELD_WARP_END) {
    uint64_t csr_val = -1;
    switch (inst.csr()) {
      case MSCRATCH:
        csr_val = w.mscratch();
        break;
      case MEPC:
        csr_val = w.mepc();
        break;
      case MCAUSE:
        csr_val = w.mcause();
        break;
      case MTVAL:
        csr_val = w.mtval();
        break;
      case MINSTRET:
        csr_val = w.minstret();
        break;
      default:
        excp = true;
    }
    for_active_threads(w.amask(), [&](int i) {
      w.gpr(i, inst.rd()) = csr_val;
    });
  } else {
    for_active_threads(w.amask(), [&](int i) {
      uint64_t csr_val = w.mhartid(i);
      switch (inst.csr()) {
        case MHARTID:
          csr_val = w.mhartid(i);
          break;
        case XLANEID:
          csr_val = i;
          break;
        default:
          excp = true;
      }
      w.gpr(i, inst.rd()) = csr_val;
    });
  }
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  if (excp) {
    w.mcause() = ILLEGAL_INSTRUCTION;
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::NORMAL};
  }
}

EXEC(mul) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) = rs1_val * rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(mulh) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) =
        static_cast<int64_t>(((static_cast<unsigned __int128>(rs1_val) *
                               static_cast<unsigned __int128>(rs2_val))) >>
                             64);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(mulhsu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) =
        static_cast<int64_t>(((static_cast<unsigned __int128>(rs1_val) *
                               static_cast<unsigned __int128>(rs2_val))) >>
                             64);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(mulhu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    w.gpr(i, inst.rd()) =
        static_cast<int64_t>(((static_cast<unsigned __int128>(rs1_val) *
                               static_cast<unsigned __int128>(rs2_val))) >>
                             64);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(div) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    /* div by zero returns -1 */
    w.gpr(i, inst.rd()) = (rs2_val == 0) ? -1 : rs1_val / rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(divu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    /* divu by zero returns 2^64-1 */
    w.gpr(i, inst.rd()) = (rs2_val == 0) ? ~0 : rs1_val / rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(rem) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int64_t rs1_val = w.gpr(i, inst.rs1());
    int64_t rs2_val = w.gpr(i, inst.rs2());
    /* rem by zero returns rs1 per RISC-V spec */
    w.gpr(i, inst.rd()) = (rs2_val == 0) ? rs1_val : rs1_val % rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(remu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1_val = w.gpr(i, inst.rs1());
    uint64_t rs2_val = w.gpr(i, inst.rs2());
    /* remu by zero returns rs1 per RISC-V spec */
    w.gpr(i, inst.rd()) = (rs2_val == 0) ? rs1_val : rs1_val % rs2_val;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(lwu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint64_t res = w.dmem_if()->lwu(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(ld) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint64_t res = w.dmem_if()->ld(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(sd) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    w.remap_stack_addr(&addr);
    addrs[i] = addr;
    uint64_t data = w.gpr(i, inst.rs2());
    w.dmem_if()->sd(addr, data);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(addiw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t imm_val = inst.simm() & 0xFFFFFFFF;
    uint32_t res = rs1_val + imm_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(slliw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t imm_val = inst.simm() & 0x1F;
    uint32_t res = rs1_val << imm_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(srliw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t imm_val = inst.simm() & 0x1F;
    uint32_t res = rs1_val >> imm_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sraiw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t imm_val = inst.simm() & 0x1F;
    uint32_t res = rs1_val >> imm_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(addw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    uint32_t res = rs1_val + rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(subw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    uint32_t res = rs1_val - rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sllw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0x1F;
    uint32_t res = rs1_val << rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(srlw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0x1F;
    uint32_t res = rs1_val >> rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(sraw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0x1F;
    uint32_t res = rs1_val >> rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(res));
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(mulw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    int32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    int32_t res = rs1_val * rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(res);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(divw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    int32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    /* divw by zero returns -1 */
    int32_t res = (rs2_val == 0) ? -1 : rs1_val / rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(res);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(divuw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    /* divuw by zero returns 2^32-1 */
    uint32_t res = (rs2_val == 0) ? ~0 : rs1_val / rs2_val;
    w.gpr(i, inst.rd()) = static_cast<uint64_t>(res);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(remw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    int32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    int32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    /* remw by zero returns rs1 */
    int32_t res = (rs2_val == 0) ? rs1_val : rs1_val % rs2_val;
    w.gpr(i, inst.rd()) = static_cast<int64_t>(res);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(remuw) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t rs1_val = w.gpr(i, inst.rs1()) & 0xFFFFFFFF;
    uint32_t rs2_val = w.gpr(i, inst.rs2()) & 0xFFFFFFFF;
    /* remuw by zero returns rs1 */
    uint32_t res = (rs2_val == 0) ? rs1_val : rs1_val % rs2_val;
    w.gpr(i, inst.rd()) = static_cast<uint64_t>(res);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(flw) {
  trace_inst(w, inst);
  abort();
}

EXEC(fsw) {
  trace_inst(w, inst);
  abort();
}

EXEC(fmadd_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_mulAdd(to_float32(w.gpr(i, inst.rs1())),
                          to_float32(w.gpr(i, inst.rs2())),
                          to_float32(w.gpr(i, inst.rs3())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmsub_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs3 = w.gpr(i, inst.rs3()) ^ F32_SIGN;
    auto res =
        f32_mulAdd(to_float32(w.gpr(i, inst.rs1())),
                   to_float32(w.gpr(i, inst.rs2())), to_float32(neg_rs3));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fnmadd_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs1 = w.gpr(i, inst.rs1()) ^ F32_SIGN;
    auto neg_rs3 = w.gpr(i, inst.rs3()) ^ F32_SIGN;

    auto res = f32_mulAdd(to_float32(neg_rs1), to_float32(w.gpr(i, inst.rs2())),
                          to_float32(neg_rs3));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fnmsub_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs1 = w.gpr(i, inst.rs1()) ^ F32_SIGN;

    auto res = f32_mulAdd(to_float32(neg_rs1), to_float32(w.gpr(i, inst.rs2())),
                          to_float32(w.gpr(i, inst.rs3())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fadd_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_add(to_float32(w.gpr(i, inst.rs1())),
                       to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsub_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_sub(to_float32(w.gpr(i, inst.rs1())),
                       to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmul_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_mul(to_float32(w.gpr(i, inst.rs1())),
                       to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fdiv_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_div(to_float32(w.gpr(i, inst.rs1())),
                       to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsqrt_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_sqrt(to_float32(w.gpr(i, inst.rs1())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnj_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t sign = w.gpr(i, inst.rs2()) & F32_SIGN;
    w.gpr(i, inst.rd()) = sign | (w.gpr(i, inst.rs1()) & ~F32_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnjn_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t sign = ~w.gpr(i, inst.rs2()) & F32_SIGN;
    w.gpr(i, inst.rd()) = sign | (w.gpr(i, inst.rs1()) & ~F32_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnjx_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t sign1 = w.gpr(i, inst.rs1()) & F32_SIGN;
    uint32_t sign2 = w.gpr(i, inst.rs2()) & F32_SIGN;
    w.gpr(i, inst.rd()) = (sign1 ^ sign2) | (w.gpr(i, inst.rs1()) & ~F32_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmin_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    uint32_t a = w.gpr(i, inst.rs1());
    uint32_t b = w.gpr(i, inst.rs2());
    uint32_t res;
    float32_t fa = to_float32(a), fb = to_float32(b);
    if (isNaNF32UI(a) & isNaNF32UI(b)) {
      res = defaultNaNF32UI;
    } else if ((f32_lt_quiet(fa, fb) || (f32_eq(fa, fb) && (a & F32_SIGN)) ||
                isNaNF32UI(b))) {
      /* f32_eq check is required for -0.0 < +0.0 */
      res = a;
    } else {
      res = b;
    }
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmax_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    uint32_t a = w.gpr(i, inst.rs1());
    uint32_t b = w.gpr(i, inst.rs2());
    uint32_t res;
    float32_t fa = to_float32(a), fb = to_float32(b);
    if (isNaNF32UI(a) & isNaNF32UI(b)) {
      res = defaultNaNF32UI;
    } else if ((f32_lt_quiet(fb, fa) || (f32_eq(fb, fa) && (b & F32_SIGN)) ||
                isNaNF32UI(b))) {
      res = a;
    } else {
      res = b;
    }
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_w_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float32(w.gpr(i, inst.rs1()));
    auto res = f32_to_i32(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = static_cast<int64_t>(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_wu_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float32(w.gpr(i, inst.rs1()));
    auto res = f32_to_ui32(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = static_cast<uint64_t>(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmv_x_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  /* ZFinx does not support fmv.x.w */
  return {ExecResult::State::UNIMPL};
}

EXEC(feq_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f32_eq(to_float32(w.gpr(i, inst.rs1())),
                      to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(flt_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f32_lt(to_float32(w.gpr(i, inst.rs1())),
                      to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fle_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f32_le(to_float32(w.gpr(i, inst.rs1())),
                      to_float32(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fclass_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint32_t a = w.gpr(i, inst.rs1());
    bool infOrNaN = (0xff == expF32UI(a));
    bool subnormOrZero = (0 == expF32UI(a));
    bool sign = signF32UI(a);
    bool fracZero = (0 == fracF32UI(a));
    bool isNaN = isNaNF32UI(a);
    bool isSNaN = isSigNaNF32UI(a);
    uint32_t res = (sign && infOrNaN && fracZero) << 0 |
                   (sign && !infOrNaN && !subnormOrZero) << 1 |
                   (sign && subnormOrZero && !fracZero) << 2 |
                   (sign && subnormOrZero && fracZero) << 3 |
                   (!sign && infOrNaN && fracZero) << 7 |
                   (!sign && !infOrNaN && !subnormOrZero) << 6 |
                   (!sign && subnormOrZero && !fracZero) << 5 |
                   (!sign && subnormOrZero && fracZero) << 4 |
                   (isNaN && isSNaN) << 8 | (isNaN && !isSNaN) << 9;
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_s_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = i32_to_f32(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_s_wu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = ui32_to_f32(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmv_w_x) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  /* ZFinx does not support fmv.w.x */
  return {ExecResult::State::UNIMPL};
}

EXEC(fcvt_l_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float32(w.gpr(i, inst.rs1()));
    auto res = f32_to_i64(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_lu_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float32(w.gpr(i, inst.rs1()));
    auto res = f32_to_ui64(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_s_l) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = i64_to_f32(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_s_lu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = ui64_to_f32(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fld) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    addrs[i] = addr;
    uint64_t res = w.dmem_if()->ld(addr);
    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(fsd) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> addrs;
  for_active_threads(w.amask(), [&](int i) {
    uint64_t addr = w.gpr(i, inst.rs1()) + inst.simm();
    addrs[i] = addr;
    uint64_t data = w.gpr(i, inst.rs2());
    w.dmem_if()->sd(addr, data);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  trace_mem(w, addrs);
  return {ExecResult::State::NORMAL};
}

EXEC(fmadd_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_mulAdd(to_float64(w.gpr(i, inst.rs1())),
                          to_float64(w.gpr(i, inst.rs2())),
                          to_float64(w.gpr(i, inst.rs3())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmsub_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs3 = w.gpr(i, inst.rs3()) ^ F64_SIGN;
    auto res =
        f64_mulAdd(to_float64(w.gpr(i, inst.rs1())),
                   to_float64(w.gpr(i, inst.rs2())), to_float64(neg_rs3));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fnmsub_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs1 = w.gpr(i, inst.rs1()) ^ F64_SIGN;

    auto res = f64_mulAdd(to_float64(neg_rs1), to_float64(w.gpr(i, inst.rs2())),
                          to_float64(w.gpr(i, inst.rs3())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fnmadd_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto neg_rs1 = w.gpr(i, inst.rs1()) ^ F64_SIGN;
    auto neg_rs3 = w.gpr(i, inst.rs3()) ^ F64_SIGN;

    auto res = f64_mulAdd(to_float64(neg_rs1), to_float64(w.gpr(i, inst.rs2())),
                          to_float64(neg_rs3));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fadd_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_add(to_float64(w.gpr(i, inst.rs1())),
                       to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsub_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_sub(to_float64(w.gpr(i, inst.rs1())),
                       to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmul_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_mul(to_float64(w.gpr(i, inst.rs1())),
                       to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fdiv_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_div(to_float64(w.gpr(i, inst.rs1())),
                       to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsqrt_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_sqrt(to_float64(w.gpr(i, inst.rs1())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnj_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t sign = w.gpr(i, inst.rs2()) & F64_SIGN;
    w.gpr(i, inst.rd()) = sign | (w.gpr(i, inst.rs1()) & ~F64_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnjn_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t sign = ~w.gpr(i, inst.rs2()) & F64_SIGN;
    w.gpr(i, inst.rd()) = sign | (w.gpr(i, inst.rs1()) & ~F64_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsgnjx_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t sign1 = w.gpr(i, inst.rs1()) & F64_SIGN;
    uint64_t sign2 = w.gpr(i, inst.rs2()) & F64_SIGN;
    w.gpr(i, inst.rd()) = (sign1 ^ sign2) | (w.gpr(i, inst.rs1()) & ~F64_SIGN);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmin_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    uint64_t a = w.gpr(i, inst.rs1());
    uint64_t b = w.gpr(i, inst.rs2());
    uint64_t res;
    float64_t fa = to_float64(a), fb = to_float64(b);
    if (isNaNF64UI(a) & isNaNF64UI(b)) {
      res = defaultNaNF32UI;
    } else if ((f64_lt_quiet(fa, fb) || (f64_eq(fa, fb) && (a & F64_SIGN)) ||
                isNaNF64UI(b))) {
      res = a;
    } else {
      res = b;
    }
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmax_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    uint64_t a = w.gpr(i, inst.rs1());
    uint64_t b = w.gpr(i, inst.rs2());
    uint64_t res;
    float64_t fa = to_float64(a), fb = to_float64(b);
    if (isNaNF64UI(a) & isNaNF64UI(b)) {
      res = defaultNaNF64UI;
    } else if ((f64_lt_quiet(fb, fa) || (f64_eq(fb, fa) && (b & F64_SIGN)) ||
                isNaNF64UI(b))) {
      res = a;
    } else {
      res = b;
    }
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_s_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f64_to_f32(to_float64(w.gpr(i, inst.rs1())));
    w.gpr(i, inst.rd()) = from_float32(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_d_s) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = f32_to_f64(to_float32(w.gpr(i, inst.rs1())));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(feq_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f64_eq(to_float64(w.gpr(i, inst.rs1())),
                      to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(flt_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f64_lt(to_float64(w.gpr(i, inst.rs1())),
                      to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fle_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    bool res = f64_le(to_float64(w.gpr(i, inst.rs1())),
                      to_float64(w.gpr(i, inst.rs2())));
    w.gpr(i, inst.rd()) = res ? 1 : 0;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fclass_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t a = w.gpr(i, inst.rs1());

    bool infOrNaN = (0x7ff == expF64UI(a));
    bool subnormOrZero = (0 == expF64UI(a));
    bool sign = signF64UI(a);
    bool fracZero = (0 == fracF64UI(a));
    bool isNaN = isNaNF64UI(a);
    bool isSNaN = isSigNaNF64UI(a);

    // Result calculation logic remains exactly the same
    uint32_t res = (sign && infOrNaN && fracZero) << 0 |
                   (sign && !infOrNaN && !subnormOrZero) << 1 |
                   (sign && subnormOrZero && !fracZero) << 2 |
                   (sign && subnormOrZero && fracZero) << 3 |
                   (!sign && infOrNaN && fracZero) << 7 |
                   (!sign && !infOrNaN && !subnormOrZero) << 6 |
                   (!sign && subnormOrZero && !fracZero) << 5 |
                   (!sign && subnormOrZero && fracZero) << 4 |
                   (isNaN && isSNaN) << 8 | (isNaN && !isSNaN) << 9;

    w.gpr(i, inst.rd()) = res;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_w_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float64(w.gpr(i, inst.rs1()));
    auto res = f64_to_i32(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = static_cast<int64_t>(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_wu_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float64(w.gpr(i, inst.rs1()));
    auto res = f64_to_ui32(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = static_cast<uint64_t>(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_d_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = i32_to_f64(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_d_wu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = ui32_to_f64(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_l_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float64(w.gpr(i, inst.rs1()));
    auto res = f64_to_i64(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_lu_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto f = to_float64(w.gpr(i, inst.rs1()));
    auto res = f64_to_ui64(f, softfloat_rm(inst.rm()), true);
    w.gpr(i, inst.rd()) = res;
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmv_x_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  /* FDinx does not support fmv.x.d */
  return {ExecResult::State::UNIMPL};
}

EXEC(fcvt_d_l) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = i64_to_f64(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fcvt_d_lu) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    softfloat_init(softfloat_rm(inst.rm()));
    auto res = ui64_to_f64(w.gpr(i, inst.rs1()));
    w.gpr(i, inst.rd()) = from_float64(res);
    w.fcsr(i) |= softfloat_exceptionFlags;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fmv_d_x) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  /* FDinx does not support fmv.d.x */
  return {ExecResult::State::UNIMPL};
}

EXEC(fsa_pri_raise_n) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.prio(i) += inst.rs2();
    w.prio(i) = std::min(w.prio(i), 6U);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsa_pri_lower_n) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.prio(i) -= inst.rs2();
    w.prio(i) = std::max(w.prio(i), 0U);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsa_pri_reset) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.prio(i) = 0;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

/* Will wait until all threads in the warp reach bar */
EXEC(fsa_bar) {
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    w.pc(i) = w.pc(i) + 4;
    w.bmask()[i] = 1;
  });

  /* Check if all threads have been barred */
  bool ones = true;
  for (auto &d : w.bmask()) {
    ones &= d;
  }

  if (ones) {
    return {ExecResult::State::BARRED};
  } else {
    return {ExecResult::State::DIVERGED};
  }
}

EXEC(gfx_rop) {
  uint64_t pc = 0;
  for_active_threads(w.amask(), [&](int i) {
    uint32_t pos = w.gpr(i, inst.rs1());
    uint32_t depth = w.gpr(i, inst.rs2());
    uint32_t color = w.gpr(i, inst.rs3());
    w.rop_if()->rop_submit(pos, depth, color);
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(gfx_tex) {
  uint64_t pc = 0;
  for_active_threads(w.amask(), [&](int i) {
    uint32_t u = w.gpr(i, inst.rs1());
    uint32_t v = w.gpr(i, inst.rs2());
    uint32_t lod = w.gpr(i, inst.rs3());
    uint8_t tex_id = inst.rm();
    uint32_t color = w.tex_if()->tex_sample(tex_id, u, v, lod);
    w.gpr(i, inst.rd()) = color;
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(fsa_swap) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  std::array<uint64_t, NUM_THREADS> val = {0};
  /* To prevent error when rd overlaps with src, separate into to for active
   * loops */
  for_active_threads(w.amask(), [&](int i) {
    uint32_t lane = w.gpr(i, inst.rs2());
    assert(lane >= 0 && lane < NUM_THREADS);
    val[i] = w.gpr(lane, inst.rs1());
  });
  for_active_threads(w.amask(), [&](int i) {
    w.gpr(i, inst.rd()) = val[i];
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(czero_eqz) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    if (rs2 == 0) {
      w.gpr(i, inst.rd()) = 0;
    } else {
      w.gpr(i, inst.rd()) = rs1;
    }
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(czero_neq) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    if (rs2 != 0) {
      w.gpr(i, inst.rd()) = 0;
    } else {
      w.gpr(i, inst.rd()) = rs1;
    }
    w.pc(i) = w.pc(i) + 4;
    pc = w.pc(i);
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoswap_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.exchange(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoadd_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_add(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoxor_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_xor(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoand_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_and(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoor_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_or(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

/* There is no fetch_min/max so we have to implement with CAS loop */
EXEC(amomin_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    int32_t old_val = amo.load(std::memory_order_relaxed);
    int32_t new_val;
    do {
      new_val = (rs2 < old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = static_cast<int64_t>(old_val);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amomax_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int32_t> amo(
        *reinterpret_cast<int32_t *>(w.dmem_if()->dmi + rs1));
    int32_t old_val = amo.load(std::memory_order_relaxed);
    int32_t new_val;
    do {
      new_val = (rs2 > old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = static_cast<int64_t>(old_val);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amominu_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<uint32_t> amo(
        *reinterpret_cast<uint32_t *>(w.dmem_if()->dmi + rs1));
    uint32_t old_val = amo.load(std::memory_order_relaxed);
    uint32_t new_val;
    do {
      new_val = (rs2 < old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(old_val));
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amomaxu_w) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<uint32_t> amo(
        *reinterpret_cast<uint32_t *>(w.dmem_if()->dmi + rs1));
    uint32_t old_val = amo.load(std::memory_order_relaxed);
    uint32_t new_val;
    do {
      new_val = (rs2 > old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = static_cast<int64_t>(static_cast<int32_t>(old_val));
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoswap_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.exchange(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoadd_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_add(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoxor_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_xor(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoand_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_and(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amoor_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    w.gpr(i, inst.rd()) = amo.fetch_or(rs2, std::memory_order_seq_cst);
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

/* There is no fetch_min/max so we have to implement with CAS loop */
EXEC(amomin_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    int64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    int64_t old_val = amo.load(std::memory_order_relaxed);
    int64_t new_val;
    do {
      new_val = (rs2 < old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = old_val;
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amomax_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    int64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<int64_t> amo(
        *reinterpret_cast<int64_t *>(w.dmem_if()->dmi + rs1));
    int64_t old_val = amo.load(std::memory_order_relaxed);
    int64_t new_val;
    do {
      new_val = (rs2 > old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = old_val;
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amominu_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<uint64_t> amo(
        *reinterpret_cast<uint64_t *>(w.dmem_if()->dmi + rs1));
    uint64_t old_val = amo.load(std::memory_order_relaxed);
    uint64_t new_val;
    do {
      new_val = (rs2 < old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = old_val;
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

EXEC(amomaxu_d) {
  uint64_t pc = 0;
  trace_inst(w, inst);
  for_active_threads(w.amask(), [&](int i) {
    uint64_t rs1 = w.gpr(i, inst.rs1());
    uint64_t rs2 = w.gpr(i, inst.rs2());
    std::atomic_ref<uint64_t> amo(
        *reinterpret_cast<uint64_t *>(w.dmem_if()->dmi + rs1));
    uint64_t old_val = amo.load(std::memory_order_relaxed);
    uint64_t new_val;
    do {
      new_val = (rs2 > old_val) ? rs2 : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    w.gpr(i, inst.rd()) = old_val;
    w.pc(i) = w.pc(i) + 4;
  });
  return {ExecResult::State::NORMAL};
}

const ExecOp exec_table[] = {
    exec_undef,
    exec_lui,
    exec_auipc,
    exec_jal,
    exec_jalr,
    exec_beq,
    exec_bne,
    exec_blt,
    exec_bge,
    exec_bltu,
    exec_bgeu,
    exec_lb,
    exec_lh,
    exec_lw,
    exec_lbu,
    exec_lhu,
    exec_sb,
    exec_sh,
    exec_sw,
    exec_addi,
    exec_slti,
    exec_sltiu,
    exec_xori,
    exec_ori,
    exec_andi,
    exec_slli,
    exec_srli,
    exec_srai,
    exec_add,
    exec_sub,
    exec_sll,
    exec_slt,
    exec_sltu,
    exec_xor,
    exec_srl,
    exec_sra,
    exec_or,
    exec_and,
    exec_ecall,
    exec_ebreak,

    exec_csrrw,
    exec_csrrs,
    exec_csrrc,
    exec_csrrwi,
    exec_csrrsi,
    exec_csrrci,

    exec_mul,
    exec_mulh,
    exec_mulhsu,
    exec_mulhu,
    exec_div,
    exec_divu,
    exec_rem,
    exec_remu,

    exec_lwu,
    exec_ld,
    exec_sd,
    exec_addiw,
    exec_slliw,
    exec_srliw,
    exec_sraiw,
    exec_addw,
    exec_subw,
    exec_sllw,
    exec_srlw,
    exec_sraw,

    exec_mulw,
    exec_divw,
    exec_divuw,
    exec_remw,
    exec_remuw,

    exec_flw,
    exec_fsw,
    exec_fmadd_s,
    exec_fmsub_s,
    exec_fnmadd_s,
    exec_fnmsub_s,
    exec_fadd_s,
    exec_fsub_s,
    exec_fmul_s,
    exec_fdiv_s,
    exec_fsqrt_s,
    exec_fsgnj_s,
    exec_fsgnjn_s,
    exec_fsgnjx_s,
    exec_fmin_s,
    exec_fmax_s,
    exec_fcvt_w_s,
    exec_fcvt_wu_s,
    exec_fmv_x_w,
    exec_feq_s,
    exec_flt_s,
    exec_fle_s,
    exec_fclass_s,
    exec_fcvt_s_w,
    exec_fcvt_s_wu,
    exec_fmv_w_x,

    exec_fcvt_l_s,
    exec_fcvt_lu_s,
    exec_fcvt_s_l,
    exec_fcvt_s_lu,

    exec_fld,
    exec_fsd,
    exec_fmadd_d,
    exec_fmsub_d,
    exec_fnmsub_d,
    exec_fnmadd_d,
    exec_fadd_d,
    exec_fsub_d,
    exec_fmul_d,
    exec_fdiv_d,
    exec_fsqrt_d,
    exec_fsgnj_d,
    exec_fsgnjn_d,
    exec_fsgnjx_d,
    exec_fmin_d,
    exec_fmax_d,
    exec_fcvt_s_d,
    exec_fcvt_d_s,
    exec_feq_d,
    exec_flt_d,
    exec_fle_d,
    exec_fclass_d,
    exec_fcvt_w_d,
    exec_fcvt_wu_d,
    exec_fcvt_d_w,
    exec_fcvt_d_wu,

    exec_fcvt_l_d,
    exec_fcvt_lu_d,
    exec_fmv_x_d,
    exec_fcvt_d_l,
    exec_fcvt_d_lu,
    exec_fmv_d_x,

    exec_czero_eqz,
    exec_czero_neq,

    exec_amoswap_w,
    exec_amoadd_w,
    exec_amoxor_w,
    exec_amoand_w,
    exec_amoor_w,
    exec_amomin_w,
    exec_amomax_w,
    exec_amominu_w,
    exec_amomaxu_w,
    exec_amoswap_d,
    exec_amoadd_d,
    exec_amoxor_d,
    exec_amoand_d,
    exec_amoor_d,
    exec_amomin_d,
    exec_amomax_d,
    exec_amominu_d,
    exec_amomaxu_d,

    exec_fsa_pri_raise_n,
    exec_fsa_pri_lower_n,
    exec_fsa_pri_reset,
    exec_fsa_bar,

    exec_gfx_rop,
    exec_gfx_tex,
    exec_fsa_swap,
};

#undef EXEC
