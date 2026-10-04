#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "BS_thread_pool.hpp"
#include "core/if_mem.h"
#include "core/program.h"
#include "core/trace.h"
#include "core/types.h"
#include "core/uscsim.h"
#include "debug/rsp_stub.h"

enum class PtrType {
  kInfo,
  kArg,
  kState,
  kStackBase,
  kStackSize,
  kLocalMemBase,
  kLocalMemSize,
};

struct SimDeviceConfig {
  bool debug = false;
  bool mt = false;
  bool mt2 = false;
  bool simd = false;
  bool ct = false;
  bool aot = false;
  bool cuda = false;
  bool cuda_vs = false;
  bool cuda_vsfs = false;
  bool cuda_full = false;
  bool binblk = false;
  bool bench = false;
  bool sremap = false;
  int num_threads = 0;
  int maxreg = 0;
  std::string ptx_file;
};

struct SimDevice : public IF_MEM {
  explicit SimDevice(std::size_t mem_size, SimDeviceConfig config);
  ~SimDevice();

  void validate_config(const SimDeviceConfig &cfg);

  bool update_id(unsigned int &x, unsigned int &y, unsigned int &z,
                 unsigned int num_x, unsigned int num_y, unsigned int num_z);

  static unsigned int calc_block_id(unsigned int x, unsigned int y,
                                    unsigned int z, unsigned int num_x,
                                    unsigned int num_y);

  int launch_batch_workgroup(int usc_id, int num_wg, Program *k,
                             uint64_t trampoline, Dim3 start_id, Dim3 wg_dim,
                             Dim3 kernel_dim, TraceStats *stats = nullptr);

  int load_elf(Program *k);
  void set_pointer(PtrType ptr, uint64_t value);
  int launch_vs(Program *k, uint32_t wg_size);
  int launch_kernel(Program *k, const std::string &kernel_name,
                    Dim3 global_size, Dim3 local_size);
  int launch_kernel_mt(Program *k, const std::string &kernel_name,
                       Dim3 global_size, Dim3 local_size);
#ifdef SIMTSIM_CUDA
  int launch_kernel_cu(Program *k, const std::string &kernel_name,
                       Dim3 global_size, Dim3 local_size);
#endif

  int write_mem(uint64_t addr, size_t size, const uint8_t *buf);
  int read_mem(uint8_t *buf, uint64_t addr, size_t size);

  int64_t ld(uint64_t addr) override;
  int64_t lw(uint64_t addr) override;
  int64_t lh(uint64_t addr) override;
  int64_t lb(uint64_t addr) override;
  uint64_t lwu(uint64_t addr) override;
  uint64_t lhu(uint64_t addr) override;
  uint64_t lbu(uint64_t addr) override;

  void sd(uint64_t addr, uint64_t value) override;
  void sw(uint64_t addr, uint32_t value) override;
  void sh(uint64_t addr, uint16_t value) override;
  void sb(uint64_t addr, uint8_t value) override;

  size_t max_mem_size() const;

  std::unique_ptr<USCSimBase> usc_;
  std::unique_ptr<RSPStub> rsp_stub_;
  std::unique_ptr<uint8_t[]> mem_;
  std::unique_ptr<BS::thread_pool<>> thread_pool_;
  std::vector<USCSim> usc_arr_;
  size_t mem_size_;
  uint64_t info_ptr;
  uint64_t arg_ptr;
  uint64_t gfxstate_ptr;
  uint64_t stack_base;
  uint64_t stack_size;
  uint64_t local_mem_base;
  uint64_t local_mem_size;
  SimDeviceConfig config_;
};
