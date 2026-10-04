#include "uscsim.h"

#include <fmt/core.h>
#include <fmt/ranges.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include "decode.h"
#include "execute.h"
#ifdef USCSIM_SIMD
#include "execute_simd.h"
#endif
#include "if_mem.h"
#include "if_tex.h"
#include "instr.h"

void USCSim::reset_inst_count() { inst_count_ = 0; }

uint64_t USCSim::get_inst_count() const { return inst_count_; }

void USCSim::set_stack_remapper(const StackRemapper &r) { stack_remapper_ = r; }

/* Setup Warp context
  1. set pc
  2. set info ptr in mscratch
  3. set cwid (calc with wid(hardware), cwm) in mhartid
*/
static void setup_warp(Warp &w, int wid, IF_MEM *mem, IF_ROP *rop, IF_TEX *tex,
                       uint64_t info_ptr, uint64_t pc, uint64_t mhartid,
                       const StackRemapper &remapper) {
  w.set_wid(wid);
  w.set_imem_if(mem);
  w.set_dmem_if(mem);
  w.set_rop_if(rop);
  w.set_tex_if(tex);
  w.amask().fill(1);
  w.dmask().fill(0);
  w.bmask().fill(0);
  w.state() = Warp::ACTIVE;
  w.mscratch() = info_ptr;
  for (int j = 0; j < NUM_THREADS; j++) {
    w.pc(j) = pc;
    w.mhartid(j) = mhartid + j;
  }
  w.dmi() = mem->dmi;
  w.reset_trace();
  w.set_stack_remapper(remapper);
}

void USCSim::launch_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                              uint64_t num_threads, TraceStats *stats) {
  int num_warps =
      num_threads / NUM_THREADS + (num_threads % NUM_THREADS ? 1 : 0);
  warps_.resize(num_warps, Warp{this});
  if (debug_warp_c_ >= num_warps) {
    debug_warp_c_ = 0;
  }
  if (debug_warp_g_ >= num_warps) {
    debug_warp_g_ = 0;
  }
  for (int i = 0; i < num_warps; i++) {
    auto &w = warps_[i];
    setup_warp(w, wid_base_ + i, mem_if_, rop_if_, tex_if_, info_ptr, kernel_pc,
               i * NUM_THREADS, stack_remapper_);

    /* Handle partial warp */
    if (i == num_warps - 1) {
      int active_threads = num_threads - i * NUM_THREADS;
      for (int j = active_threads; j < NUM_THREADS; j++) {
        w.dmask()[j] = 1;
        w.bmask()[j] = 1;
        w.amask()[j] = 0;
      }
    }
  }
  wid_base_ += num_warps;

  static bool first = true;
  if (debug_hook_ && first) {
    debug_hook_->on_break(-1);
    first = false;
  }

  wg_sim();

  for (auto &w : warps_) {
    if (w.mcause() != ECALL_FROM_M) {
      /* Record exceptions other than kernel done */
      fmt::print("Exception occured other than ecall\n");
    }
  }

  /* Collect stat */
  if (stats) {
    for (auto &w : warps_) {
      for (int i = 0; i < IC_COUNT; i++) {
        stats->instr_count_[i] += w.stats().instr_count_[i];
      }
      for (int i = 0; i < NUM_THREADS + 1; i++) {
        stats->lane_hist_[i] += w.stats().lane_hist_[i];
      }
      stats->mem_warp_count_ += w.stats().mem_warp_count_;
      stats->mem_lane_count_ += w.stats().mem_lane_count_;
      stats->mem_cacheline_count_ += w.stats().mem_cacheline_count_;
    }
  }
}

USCSim::USCSim(IF_MEM *mem, uint64_t mem_size, bool enable_simd, bool enable_ct,
               bool enable_aot, bool enable_bench)
    : USCSimBase(mem, enable_bench),
      warp_sim_(nullptr),
      debug_hook_(nullptr),
      debug_warp_g_(0),
      debug_warp_c_(0),
      mem_size_(mem_size),
      enable_simd_(enable_simd),
      enable_ct_(enable_ct),
      enable_aot_(enable_aot),
      inst_count_(0),
      wid_base_(0) {
  if (enable_simd_) {
#ifdef USCSIM_SIMD
    warp_sim_ =
        enable_aot_ ? &USCSim::warp_sim_simd_aot : &USCSim::warp_sim_simd;
#else
    fmt::print("SIMD not supported on this machine\n");
    abort();
#endif
  } else if (enable_aot_) {
    warp_sim_ = &USCSim::warp_sim_aot;
  } else if (enable_ct_) {
    warp_sim_ = &USCSim::warp_sim_ct;
  } else {
    warp_sim_ = &USCSim::warp_sim;
  }
}
USCSim::USCSim(IF_MEM *mem, uint64_t mem_size, IF_ROP *rop, IF_TEX *tex,
               bool enable_simd, bool enable_ct, bool enable_aot,
               bool enable_bench)
    : USCSimBase(mem, rop, tex, enable_bench),
      warp_sim_(nullptr),
      debug_hook_(nullptr),
      debug_warp_g_(0),
      debug_warp_c_(0),
      mem_size_(mem_size),
      enable_simd_(enable_simd),
      enable_ct_(enable_ct),
      enable_aot_(enable_aot),
      inst_count_(0),
      wid_base_(0) {
  if (enable_simd_) {
#ifdef USCSIM_SIMD
    warp_sim_ =
        enable_aot_ ? &USCSim::warp_sim_simd_aot : &USCSim::warp_sim_simd;
#else
    fmt::print("SIMD not supported on this machine\n");
    abort();
#endif
  } else if (enable_aot_) {
    warp_sim_ = &USCSim::warp_sim_aot;
  } else if (enable_ct_) {
    warp_sim_ = &USCSim::warp_sim_ct;
  } else {
    warp_sim_ = &USCSim::warp_sim;
  }
}

void USCSim::release_bar() {
  bool bar = true;
  for (auto &w : warps_) {
    bar &= w.state() == Warp::State::BARRIER;
  }

  if (bar) {
    for (auto &w : warps_) {
      w.state() = Warp::State::ACTIVE;
      for (int j = 0; j < NUM_THREADS; j++) {
        w.bmask()[j] = w.dmask()[j];
      }
    }
  }
}

USCSim::~USCSim() {}

bool USCSim::check_exception() {
  for (auto &w : warps_) {
    if (w.state() == Warp::State::EXCEPTION && w.mcause() != ECALL_FROM_M) {
      return true;
    }
  }
  return false;
}

bool USCSim::check_kernel_done() {
  bool done = true;
  for (auto &w : warps_) {
    done &= w.state() == Warp::State::EXCEPTION;
  }
  return done;
}

Warp &USCSim::find_next_warp() {
  assert(debug_warp_c_ < warps_.size());
  if (warps_[debug_warp_c_].state() == Warp::State::ACTIVE) {
    return warps_[debug_warp_c_];
  }

  for (int next_warp = 0; next_warp < warps_.size(); next_warp++) {
    if (warps_[next_warp].state() == Warp::State::ACTIVE) {
      debug_warp_c_ = next_warp;
      return warps_[next_warp];
    }
  }
  /* Asssume there is always at least one active warp */
  __builtin_unreachable();
}

void USCSim::wg_sim() {
  while (!check_kernel_done()) {
    auto &w = find_next_warp();

    std::invoke(warp_sim_, this, w);

    /* Only when barriered and exceptioned will warp_sim() return */
    release_bar();
    if (check_exception()) {
      /* Something went wrong and poses an exception */
      fmt::print("Exception occured mcause: {:x}\n", w.mcause());
      exit(-1);
    }
  }
}

static USCSimBase::SIMTMaskResult find_new_mask(Warp &w) {
  USCSimBase::SIMTMaskResult res = {0};
  for (int i = 0; i < NUM_THREADS; i++) {
    if (!w.dmask()[i] && !w.bmask()[i]) {
      res.pc = w.pc(i);
      break;
    }
  }

  for (int i = 0; i < NUM_THREADS; i++) {
    if (w.pc(i) == res.pc && !w.dmask()[i] && !w.bmask()[i]) {
      res.mask[i] = 1;
    }
  }

  return res;
}

#ifdef DEBUG_LOG
static const std::vector<std::string> rv_regname = {
    "zero", "ra", "sp", "gp", "tp",  "t0",  "t1", "t2", "s0", "s1", "a0",
    "a1",   "a2", "a3", "a4", "a5",  "a6",  "a7", "s2", "s3", "s4", "s5",
    "s6",   "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"};

static void log_pre_exec(Warp &w, uint64_t pc, uint32_t word) {
  auto amask_bin_view = w.amask() | std::views::transform([](int i) {
                          return !!i;
                        });
  fmt::print("[{:2}:{:d}] {:x} 0x{:08x}", w.wid(),
             fmt::join(amask_bin_view, ""), pc, word);
}
static uint8_t reverse4(uint8_t n) {
  n = n & 0x0F;
  return ((n & 1) << 3) | ((n & 2) << 1) | ((n & 4) >> 1) | ((n & 8) >> 3);
}

#ifdef USCSIM_SIMD
#if NUM_THREADS == 4
static void log_pre_exec_simd(VectorRegister &v, int wid, uint64_t pc,
                              uint32_t word) {
  fmt::print("[{:2}:{:04b}] {:x} 0x{:08x}", wid, reverse4(v.amask()), pc, word);
  fflush(stdout);
}

static void print_vreg(__m256i v) {
  alignas(32) uint64_t tmp[4];
  _mm256_store_si256(reinterpret_cast<__m256i *>(tmp), v);
  for (int i = 0; i < 4; i++) {
    fmt::print(" {:x}", tmp[i]);
  }
}

static void log_post_exec_simd(VectorRegister &v, RVInstr &inst,
                               ExecResult::State res) {
  if (res == ExecResult::State::EXCEPTIONED) {
    fmt::print(" EXCEPTIONIED\n");
    return;
  }
  if (res == ExecResult::State::BARRED) {
    fmt::print(" BARRED\n");
    return;
  }
  fmt::print("->[{}] =", rv_regname[inst.rd()]);
  print_vreg(v.gpr(inst.rd()));
  if (res == ExecResult::State::DIVERGED) {
    fmt::print(" DIVERGED");
  }
  fmt::print("\n");
  fflush(stdout);
}
#else
/* SIMD interpreter logging is warp=4 only */
static void log_pre_exec_simd(VectorRegister &v, int wid, uint64_t pc,
                              uint32_t word) {}
static void log_post_exec_simd(VectorRegister &v, RVInstr &inst,
                               ExecResult::State res) {}
#endif
#endif

static void log_post_exec(Warp &w, RVInstr &inst, ExecResult::State res) {
  if (res == ExecResult::State::EXCEPTIONED) {
    fmt::print(" EXCEPTIONIED\n");
    return;
  }
  if (res == ExecResult::State::BARRED) {
    fmt::print(" BARRED\n");
    return;
  }
  fmt::print("->[{}] =", rv_regname[inst.rd()]);
  for (int i = 0; i < NUM_THREADS; i++) {
    fmt::print(" {:x}", w.gpr(i, inst.rd()));
  }
  if (res == ExecResult::State::DIVERGED) {
    fmt::print(" DIVERGED");
  }
  fmt::print("\n");
}
#else
static void log_pre_exec(Warp &w, uint64_t pc, uint32_t word) {}
static void log_post_exec(Warp &w, RVInstr &inst, ExecResult::State res) {}
#ifdef USCSIM_SIMD
static void log_pre_exec_simd(VectorRegister &v, int wid, uint64_t pc,
                              uint32_t word) {}
static void log_post_exec_simd(VectorRegister &v, RVInstr &inst,
                               ExecResult::State res) {}
#endif
#endif

void USCSim::warp_sim(Warp &w) {
  /* Run until Warp state change */
  auto next = find_new_mask(w);
  uint64_t pc = next.pc;
  w.amask() = next.mask;
  RVInstr inst;
  while (true) {
    /* When in single step mode, we wait until the to be executed warp and pc
     * gets resolved in order to show rsp client. */
    if (debug_hook_ &&
        debug_hook_->should_break(warps_[debug_warp_c_].wid(), pc)) {
      debug_hook_->on_break(warps_[debug_warp_c_].wid());
    }

    uint32_t word = w.imem_if()->lw(pc);
    decode(&inst, word);
    inst_count_++;

    log_pre_exec(w, pc, word);
    auto [res] = exec_table[inst.type()](w, inst);
    w.reset_x0();
    log_post_exec(w, inst, res);

    pc += 4;

    if (res == ExecResult::State::UNIMPL) {
      fmt::print("Executed unimplemented instructions\n");
      exit(-1);
    }

    if (res == ExecResult::State::DIVERGED) {
      auto nmask = find_new_mask(w);
      pc = nmask.pc;
      w.amask() = nmask.mask;
      continue;
    }

    /* Handle exception and barrier in upper level */
    if (res == ExecResult::State::EXCEPTIONED) {
      w.state() = Warp::State::EXCEPTION;
      break;
    }

    if (res == ExecResult::State::BARRED) {
      w.state() = Warp::State::BARRIER;
      break;
    }
  }
}

void USCSim::warp_sim_ct(Warp &w) {
  auto next = find_new_mask(w);
  uint64_t pc = next.pc;
  w.amask() = next.mask;
  ExecResult res;
  while (true) {
    const auto ctb_it = ct_cache_.find(pc);
    if (ctb_it == ct_cache_.end()) {
      fmt::print("ct_cache miss at PC {:x}\n", pc);
      abort();
    }

    const auto &ctb = ctb_it->second;
    for (int i = 0; i < ctb.inst.size(); i++) {
      auto &inst = ctb.inst[i];
      auto &func = ctb.func[i];
      auto [r] = func(w, inst);
      w.reset_x0();
      res.res = r;
      pc += ctb.func.size() * 4;
    }

    if (res.res == ExecResult::State::DIVERGED) {
      auto nmask = find_new_mask(w);
      pc = nmask.pc;
      w.amask() = nmask.mask;
      continue;
    }

    /* Handle exception and barrier in upper level */
    if (res.res == ExecResult::State::EXCEPTIONED) {
      w.state() = Warp::State::EXCEPTION;
      break;
    }

    if (res.res == ExecResult::State::BARRED) {
      w.state() = Warp::State::BARRIER;
      break;
    }
  }
}

#ifdef USCSIM_SIMD
#if NUM_THREADS == 4
void USCSim::warp_sim_simd(Warp &w) {
  auto next = find_new_mask(w);
  uint64_t pc = next.pc;
  w.amask() = next.mask;

  RVInstr inst;
  VectorRegister vreg{w};
  while (true) {
    uint32_t word = w.imem_if()->lw(pc);
    decode(&inst, word);

    vreg.gpr(0) = _mm256_set1_epi64x(0);
    log_pre_exec_simd(vreg, w.wid(), pc, word);
    auto [res] = exec_simd_table[inst.type()](vreg, inst);
    log_post_exec_simd(vreg, inst, res);

    pc += 4;

    if (res == ExecResult::State::UNIMPL) {
      fmt::print("Executed unimplemented instructions\n");
      exit(-1);
    }

    if (res == ExecResult::State::DIVERGED) {
      pc = vreg.renew_mask_and_pc();
      continue;
    }

    /* Handle exception and barrier in upper level */
    if (res == ExecResult::State::EXCEPTIONED) {
      w.state() = Warp::State::EXCEPTION;
      break;
    }

    if (res == ExecResult::State::BARRED) {
      w.state() = Warp::State::BARRIER;
      break;
    }
  }
}
#else
void USCSim::warp_sim_simd(Warp &w) {
  fmt::print("SIMD interpreter requires warp size 4\n");
  abort();
}
#endif

void USCSim::warp_sim_simd_aot(Warp &w) {
  auto next = find_new_mask(w);
  uint64_t pc = next.pc;
  w.amask() = next.mask;

  RVInstr inst;
  VectorRegister vreg{w};
  while (true) {
    const auto aot_it = aot_cache_.find(pc);
    if (aot_it == aot_cache_.end()) {
      fmt::print("aot_cache miss at PC {:x}\n", pc);
      abort();
    }

    const auto &aot_fn = aot_it->second;
    auto [res] = aot_fn(&vreg);

    if (res == ExecResult::State::UNIMPL) {
      fmt::print("Executed unimplemented instructions\n");
      exit(-1);
    }

    if (res == ExecResult::State::DIVERGED) {
      pc = vreg.renew_mask_and_pc();
      continue;
    }

    /* Handle exception and barrier in upper level */
    if (res == ExecResult::State::EXCEPTIONED) {
      w.state() = Warp::State::EXCEPTION;
      break;
    }

    if (res == ExecResult::State::BARRED) {
      w.state() = Warp::State::BARRIER;
      break;
    }
  }
}
#endif

void USCSim::warp_sim_aot(Warp &w) {
  auto next = find_new_mask(w);
  uint64_t pc = next.pc;
  w.amask() = next.mask;
  RVInstr inst;
  ExecResult res;
  while (true) {
    const auto aot_it = aot_cache_.find(pc);
    if (aot_it == aot_cache_.end()) {
      fmt::print("aot_cache miss at PC {:x}\n", pc);
      abort();
    }

    const auto &aot_fn = aot_it->second;
    res = aot_fn(&w);

    if (res.res == ExecResult::State::DIVERGED) {
      auto nmask = find_new_mask(w);
      pc = nmask.pc;
      w.amask() = nmask.mask;
      continue;
    }

    /* Handle exception and barrier in upper level */
    if (res.res == ExecResult::State::EXCEPTIONED) {
      w.state() = Warp::State::EXCEPTION;
      break;
    }

    if (res.res == ExecResult::State::BARRED) {
      w.state() = Warp::State::BARRIER;
      break;
    }
  }
}

uint64_t USCSim::get_pc(int lane, int tid) {
  assert(tid >= 0 && tid < 32);
  return warps_[tid].pc(lane);
}

std::array<uint64_t, 32> USCSim::get_regs(int lane) {
  std::array<uint64_t, 32> regs;
  for (int i = 0; i < 32; i++) {
    regs[i] = warps_[debug_warp_g_].gpr(lane, i);
  }
  return regs;
}

uint64_t USCSim::read_reg(int lane, unsigned idx) {
  return warps_[debug_warp_g_].gpr(lane, idx);
}

uint64_t USCSim::get_infop(int tid) { return warps_[tid].mscratch(); }

uint64_t USCSim::get_hartid(int lane, int tid) {
  return warps_[tid].mhartid(lane);
}

uint64_t USCSim::get_amask(int lane, int tid) {
  return warps_[tid].amask()[lane];
}

uint64_t USCSim::get_bmask(int lane, int tid) {
  return warps_[tid].bmask()[lane];
}

void USCSim::write_reg(int lane, unsigned idx, uint64_t val) {
  warps_[debug_warp_g_].gpr(lane, idx) = val;
}

uint8_t USCSim::load_byte(uint64_t addr) {
  if (addr >= mem_size_) throw std::out_of_range("addr out of range");
  return mem_if_->lbu(addr);
}

void USCSim::store_byte(uint64_t addr, uint8_t val) {
  if (addr >= mem_size_) throw std::out_of_range("addr out of range");
  mem_if_->sb(addr, val);
}

int USCSim::get_num_threads() { return warps_.size(); }
int USCSim::get_thread_id(int t) { return warps_[t].wid(); }
void USCSim::set_thread_c(int tid) {
  if (tid < 0) {
    return;
  }
  for (int i = 0; i < warps_.size(); i++) {
    if (warps_[i].wid() == tid) {
      debug_warp_c_ = i;
      return;
    }
  }
  __builtin_unreachable();
}
void USCSim::set_thread_g(int tid) {
  for (int i = 0; i < warps_.size(); i++) {
    if (warps_[i].wid() == tid) {
      debug_warp_g_ = i;
      return;
    }
  }
  debug_warp_g_ = 0;
}
int USCSim::get_thread_g() { return debug_warp_g_; }
int USCSim::get_thread_c() { return debug_warp_c_; }

void USCSim::set_debug_hook(IF_DEBUG_HOOK *hook) { debug_hook_ = hook; }

void USCSim::reset_wid_base() { wid_base_ = 0; }
