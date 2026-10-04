#pragma once

#include <vector>

#include "if_debug.h"
#include "if_mem.h"
#include "if_rop.h"
#include "if_tex.h"
#include "simt.h"

class USCSim : public USCSimBase, public IF_DEBUG {
 public:
  explicit USCSim(IF_MEM *mem_if_, uint64_t mem_size, bool enable_simd,
                  bool enable_ct, bool enable_aot, bool enable_bench);
  explicit USCSim(IF_MEM *mem_if_, uint64_t mem_size, IF_ROP *rop, IF_TEX *tex,
                  bool enable_simd, bool enable_ct, bool enable_aot,
                  bool enable_bench);
  ~USCSim();

  void set_stack_remapper(const StackRemapper &r);

  void launch_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                        uint64_t num_threads,
                        TraceStats *stats = nullptr) override;
  void set_debug_hook(IF_DEBUG_HOOK *hook);

  void reset_wid_base();
  uint64_t get_inst_count() const;
  void reset_inst_count();

 private:
  std::vector<Warp> warps_;

  using WarpSim = void (USCSim::*)(Warp &w);
  WarpSim warp_sim_;

  void wg_sim();
  void warp_sim(Warp &w);
  void warp_sim_ct(Warp &w);
#ifdef USCSIM_SIMD
  void warp_sim_simd(Warp &w);
  void warp_sim_simd_aot(Warp &w);
#endif
  void warp_sim_aot(Warp &w);

  /* util */
  Warp &find_next_warp();
  void release_bar();
  bool check_exception();
  bool check_kernel_done();

  /* Debug interface */
  uint64_t get_pc(int lane, int t) override;
  std::array<uint64_t, 32> get_regs(int lane) override;
  uint64_t read_reg(int lane, unsigned idx) override;
  void write_reg(int lane, unsigned idx, uint64_t val) override;
  uint64_t get_infop(int tid) override;
  uint64_t get_hartid(int lane, int tid) override;
  uint64_t get_amask(int lane, int tid) override;
  uint64_t get_bmask(int lane, int tid) override;
  uint8_t load_byte(uint64_t addr) override;
  void store_byte(uint64_t addr, uint8_t val) override;
  int get_num_threads() override;
  int get_thread_id(int t) override;
  void set_thread_c(int) override;
  void set_thread_g(int) override;
  int get_thread_c() override;
  int get_thread_g() override;

  IF_DEBUG_HOOK *debug_hook_;
  int debug_warp_g_;
  int debug_warp_c_;

  StackRemapper stack_remapper_;

  uint64_t mem_size_;

  bool enable_simd_;
  bool enable_ct_;
  bool enable_aot_;

  uint64_t inst_count_;

  /* wid_base_ is used only for ggdb warp id */
  int wid_base_;
};
