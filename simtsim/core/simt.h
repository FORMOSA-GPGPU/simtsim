#pragma once

#include <array>
#include <cstdint>

#include "binary_translate_cache.h"
#include "if_mem.h"
#include "if_rop.h"
#include "if_tex.h"
#include "trace.h"
#include "warp_size.h"

class USCSimBase;

struct StackRemapper {
  bool enable = false;
  uint32_t stack_group_size = NUM_THREADS;
  uint64_t stack_start = 0;
  uint64_t stack_end = 0;
  uint64_t stack_size_per_thread = 1024;

  uint64_t bit_width_stack = 0;
  uint64_t mask_stack = 0;
  uint64_t bit_width_tid = 0;
  uint64_t mask_tid = 0;
  uint64_t mask_base = 0;

  void init();
  void remap(uint64_t *addr) const;
};

/* Warp Context */
class Warp {
 public:
  explicit Warp(USCSimBase *parent);

  enum State {
    IDLE,
    ACTIVE,
    BARRIER,
    EXCEPTION,
    DONE,
  };
  State state() const;
  State &state();

  /* regfile accessor */
  void reset_x0();
  uint64_t &gpr(int thread, int which);
  uint64_t gpr(int thread, int which) const;
  uint32_t &fcsr(int thread);
  uint32_t fcsr(int thread) const;
  uint64_t &pc(int thread);
  uint64_t pc(int thread) const;
  uint64_t &mscratch();
  uint64_t mscratch() const;
  uint64_t &mepc();
  uint64_t mepc() const;
  uint64_t &mcause();
  uint64_t mcause() const;
  uint64_t &mtval();
  uint64_t mtval() const;
  uint64_t &minstret();
  uint64_t minstret() const;
  uint64_t &mhartid(int thread);
  uint64_t mhartid(int thread) const;
  uint32_t &prio(int thread);
  uint32_t prio(int thread) const;
  uint8_t *&dmi();
  uint8_t *dmi() const;
  std::array<uint32_t, NUM_THREADS> &amask();
  const std::array<uint32_t, NUM_THREADS> &amask() const;
  std::array<uint32_t, NUM_THREADS> &bmask();
  const std::array<uint32_t, NUM_THREADS> &bmask() const;
  std::array<uint32_t, NUM_THREADS> &dmask();
  const std::array<uint32_t, NUM_THREADS> &dmask() const;

  void set_imem_if(IF_MEM *if_);
  IF_MEM *imem_if() const;
  void set_dmem_if(IF_MEM *if_);
  IF_MEM *dmem_if() const;
  void set_rop_if(IF_ROP *if_);
  IF_ROP *rop_if() const;
  void set_tex_if(IF_TEX *if_);
  IF_TEX *tex_if() const;

  void trace_instr(InstrClass type, int alane);
  void trace_mem(int num_activelane, int num_cachelines);
  const TraceStats &stats() const;

  uint32_t wid() const;
  void set_wid(uint32_t);
  void reset_trace();

  void set_stack_remapper(const StackRemapper &r);
  void remap_stack_addr(uint64_t *addr) const;
  void set_join_pc(uint64_t pc) { join_pc_ = pc; }
  void resume_issue_clock(uint64_t cycle) {
    // Other warps advanced the device clock without retiring on this warp.
    instret_bias_ -= cycle - minstret_;
    minstret_ = cycle;
  }

  void dump() const;

 private:
  State state_;
  /* Warp CSR */
  uint64_t mscratch_;
  uint64_t mepc_;
  uint64_t mcause_;
  uint64_t mtval_;
  uint64_t minstret_;
  uint64_t instret_bias_ = 0;
  uint64_t subgroup_size_ = 0;
  std::array<uint64_t, 3> group_id_{}, local_size_{}, global_offset_{};
  std::array<std::array<uint64_t, NUM_THREADS>, 3> local_id_{};
  /* First PC at which another runnable lane can rejoin the current block. */
  uint64_t join_pc_ = UINT64_MAX;

  /* Thread CSR */
  alignas(16) std::array<uint32_t, NUM_THREADS> prio_;
  alignas(16) std::array<uint32_t, NUM_THREADS> fcsr_;
  alignas(32) std::array<uint64_t, NUM_THREADS> mhartid_;

  /* active mask */
  alignas(16) std::array<uint32_t, NUM_THREADS> amask_;
  /* bar mask */
  alignas(16) std::array<uint32_t, NUM_THREADS> bmask_;
  /* done mask */
  alignas(16) std::array<uint32_t, NUM_THREADS> dmask_;
  alignas(32) std::array<uint64_t, NUM_THREADS> pc_;
  alignas(32) std::array<std::array<uint64_t, NUM_THREADS>, 32> gpr_;

  /* mem interface for different simulator */
  IF_MEM *imem_if_;
  IF_MEM *dmem_if_;
  IF_ROP *rop_if_;
  IF_TEX *tex_if_;
  uint8_t *dmi_;

  TraceStats stats_;

  StackRemapper stack_remapper_;

  /* Parent */
  uint32_t wid_;
  USCSimBase *parent_core_;

  friend class AOTBuilder;
  friend class VectorRegister;
};

class USCSimBase {
 public:
  explicit USCSimBase(IF_MEM *mem, bool enable_bench)
      : mem_if_(mem),
        rop_if_(nullptr),
        tex_if_(nullptr),
        enable_bench_(enable_bench) {}
  explicit USCSimBase(IF_MEM *mem, IF_ROP *rop, IF_TEX *tex, bool enable_bench)
      : mem_if_(mem), rop_if_(rop), tex_if_(tex), enable_bench_(enable_bench) {}
  virtual void launch_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                                uint64_t num_threads,
                                TraceStats *stats = nullptr) = 0;
  void set_ct_cache(const CTCache &ct_cache);
  void set_aot_cache(const AOTCache &aot_cache);
  bool enable_bench() const { return enable_bench_; }

  struct SIMTMaskResult {
    uint64_t pc;
    std::array<uint32_t, NUM_THREADS> mask;
  };

 protected:
  IF_MEM *mem_if_;
  IF_ROP *rop_if_;
  IF_TEX *tex_if_;

  /* Call threading */
  CTCache ct_cache_;
  /* AOT binary translation */
  AOTCache aot_cache_;

  bool enable_bench_;
};
