#include "simt.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

#include "fmt/core.h"
#include "if_mem.h"
#include "trace.h"

void StackRemapper::init() {
  bit_width_stack = log2(stack_size_per_thread);
  mask_stack = (1ULL << bit_width_stack) - 1;
  bit_width_tid = log2(stack_group_size);
  mask_tid = (1ULL << bit_width_tid) - 1;
  mask_base = ~((mask_tid << bit_width_stack) | mask_stack);
}

void StackRemapper::remap(uint64_t *addr) const {
  constexpr uint64_t bit_granularity = 3;
  constexpr uint64_t mask_granularity = 0x7;
  uint64_t original_addr = *addr;
  bool is_stack = original_addr >= stack_start && original_addr <= stack_end;
  if (!enable || !is_stack) {
    return;
  }
  uint64_t relative_addr = original_addr - stack_start;
  uint64_t local_stack_offset = relative_addr & mask_stack;
  uint64_t tid = (relative_addr >> bit_width_stack) & mask_tid;
  uint64_t base_addr = stack_start + (relative_addr & mask_base);
  uint64_t byte_offset = local_stack_offset & mask_granularity;
  uint64_t stack_index = local_stack_offset >> bit_granularity;
  uint64_t new_index_part = stack_index << (bit_width_tid + bit_granularity);
  uint64_t new_tid_part = tid << bit_granularity;
  *addr = base_addr + new_index_part + new_tid_part + byte_offset;
}

Warp::Warp(USCSimBase *parent)
    : state_(IDLE),
      mscratch_(0),
      mepc_(0),
      mcause_(0),
      mtval_(0),
      minstret_(0),
      imem_if_(nullptr),
      dmem_if_(nullptr),
      rop_if_(nullptr),
      tex_if_(nullptr),
      parent_core_(parent) {
  mhartid_.fill(0);
  fcsr_.fill(0);
  pc_.fill(0);
  amask_.fill(0);
  bmask_.fill(0);
  dmask_.fill(0);
  for (auto &g : gpr_) {
    g.fill(0xdeadbeef);
  }
  gpr_[0].fill(0);
  prio_.fill(0);
}
Warp::State &Warp::state() { return state_; }
Warp::State Warp::state() const { return state_; }

uint64_t &Warp::gpr(int thread, int which) { return gpr_[which][thread]; }
uint64_t Warp::gpr(int thread, int which) const { return gpr_[which][thread]; }

uint32_t &Warp::fcsr(int thread) { return fcsr_[thread]; }
uint32_t Warp::fcsr(int thread) const { return fcsr_[thread]; }

uint64_t &Warp::pc(int thread) { return pc_[thread]; }
uint64_t Warp::pc(int thread) const { return pc_[thread]; }

uint64_t &Warp::mscratch() { return mscratch_; }
uint64_t Warp::mscratch() const { return mscratch_; }

uint64_t &Warp::mepc() { return mepc_; }
uint64_t Warp::mepc() const { return mepc_; }

uint64_t &Warp::mcause() { return mcause_; }
uint64_t Warp::mcause() const { return mcause_; }

uint64_t &Warp::mtval() { return mtval_; }
uint64_t Warp::mtval() const { return mtval_; }

uint64_t &Warp::minstret() { return minstret_; }
uint64_t Warp::minstret() const { return minstret_; }

uint64_t &Warp::mhartid(int thread) { return mhartid_[thread]; }
uint64_t Warp::mhartid(int thread) const { return mhartid_[thread]; }

uint32_t &Warp::prio(int thread) { return prio_[thread]; }
uint32_t Warp::prio(int thread) const { return prio_[thread]; }

uint8_t *&Warp::dmi() { return dmi_; }
uint8_t *Warp::dmi() const { return dmi_; }

std::array<uint32_t, NUM_THREADS> &Warp::amask() { return this->amask_; }
const std::array<uint32_t, NUM_THREADS> &Warp::amask() const {
  return this->amask_;
}

std::array<uint32_t, NUM_THREADS> &Warp::bmask() { return this->bmask_; }
const std::array<uint32_t, NUM_THREADS> &Warp::bmask() const {
  return this->bmask_;
}

std::array<uint32_t, NUM_THREADS> &Warp::dmask() { return this->dmask_; }
const std::array<uint32_t, NUM_THREADS> &Warp::dmask() const {
  return this->dmask_;
}

void Warp::set_imem_if(IF_MEM *if_) { imem_if_ = if_; }
IF_MEM *Warp::imem_if() const { return imem_if_; }

void Warp::set_dmem_if(IF_MEM *if_) { dmem_if_ = if_; }
IF_MEM *Warp::dmem_if() const { return dmem_if_; }

void Warp::set_rop_if(IF_ROP *if_) { rop_if_ = if_; }
IF_ROP *Warp::rop_if() const { return rop_if_; }

void Warp::set_tex_if(IF_TEX *if_) { tex_if_ = if_; }
IF_TEX *Warp::tex_if() const { return tex_if_; }

void Warp::set_wid(uint32_t id) { wid_ = id; }

uint32_t Warp::wid() const { return wid_; }

void Warp::set_stack_remapper(const StackRemapper &r) { stack_remapper_ = r; }

void Warp::remap_stack_addr(uint64_t *addr) const {
  stack_remapper_.remap(addr);
}

void Warp::reset_x0() { gpr_[0].fill(0); }

void Warp::reset_trace() {
  std::fill(stats_.instr_count_.begin(), stats_.instr_count_.end(), 0);
  std::fill(stats_.lane_hist_.begin(), stats_.lane_hist_.end(), 0);
  stats_.mem_warp_count_ = 0;
  stats_.mem_lane_count_ = 0;
  stats_.mem_cacheline_count_ = 0;
}

void Warp::trace_instr(InstrClass type, int alane) {
  assert(type < IC_COUNT);
  assert(alane <= NUM_THREADS);
  stats_.instr_count_[type]++;
  stats_.lane_hist_[alane]++;
}

void Warp::trace_mem(int num_activelane, int num_cachelines) {
  stats_.mem_warp_count_++;
  stats_.mem_lane_count_ += num_activelane;
  stats_.mem_cacheline_count_ += num_cachelines;
}

const TraceStats &Warp::stats() const { return stats_; }

void Warp::dump() const {
  fmt::print("amask:{:b}{:b}{:b}{:b}\n", amask_[0], amask_[1], amask_[2],
             amask_[3]);
  for (int i = 0; i < 32; i++) {
    fmt::print("x{:d} = {:x} {:x} {:x} {:x}\n", i, gpr(i, 0), gpr(i, 1),
               gpr(i, 2), gpr(i, 3));
  }
}

void USCSimBase::set_ct_cache(const CTCache &ct_cache) { ct_cache_ = ct_cache; }

void USCSimBase::set_aot_cache(const AOTCache &aot_cache) {
  aot_cache_ = aot_cache;
}
