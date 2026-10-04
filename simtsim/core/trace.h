#pragma once

#include <array>
#include <cstdint>

#include "warp_size.h"

class RVInstr;

enum InstrClass {
  IC_INT_ALU = 0,
  IC_BRANCH,
  IC_LDST,
  IC_FP,
  IC_CSR,
  IC_ATOMIC,
  IC_BAR,
  IC_PRIO,
  IC_SYSTEM,
  IC_COUNT,
};

struct TraceStats {
  /* Instruction mix */
  std::array<uint64_t, IC_COUNT> instr_count_;

  /* lane_hist[k] = warp-instructions where k lanes were active */
  std::array<uint64_t, NUM_THREADS + 1> lane_hist_;

  /* warp mem instruction issued */
  uint64_t mem_warp_count_;
  /* active lane mem instruction */
  uint64_t mem_lane_count_;
  /* unique cache lines */
  uint64_t mem_cacheline_count_;
};

constexpr uint64_t TRACE_CACHE_LINE_SIZE = 64;

inline uint64_t trace_cacheline(uint64_t addr) {
  return addr / TRACE_CACHE_LINE_SIZE;
}

InstrClass get_instr_class(const RVInstr &inst);
