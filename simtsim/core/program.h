#pragma once
#include <cstdint>
#include <elfio/elfio.hpp>
#include <memory>
#include <string>
#include <vector>

#include "binary_translate_cache.h"
#include "riscv_aot.h"

#ifdef USCSIM_SIMD
#include "riscv_aot_simd.h"
#endif
#ifdef SIMTSIM_CUDA
#include "aot/riscv_aot_cuda.h"
#endif
#include "riscv_defs.h"

class Program {
 public:
  Program(const std::string &file, int ct, int aot, int simd, int cuda,
          int bench, int sremap = 0, int gfx = 0);

  std::string get_name() const;
  ELFIO::elfio &get_reader();
  uint64_t get_entry() const;
  uint64_t find_sym_addr(const std::string &name) const;

  const CTCache &get_ct_cache() const;
  void print_ct_cache() const;

  const AOTCache &get_aot_cache() const;
  std::string get_ptx_code() const;
  void print_opt_aot_module() const;
  void print_unopt_aot_module() const;
  void print_opt_aot_asm() const;

 private:
  std::string name_;
  ELFIO::elfio reader_;
  std::unique_ptr<AOTBuilder> aot_builder_;
#ifdef USCSIM_SIMD
  std::unique_ptr<AOTSIMDBuilder> aot_simd_builder_;
#endif
#ifdef SIMTSIM_CUDA
  std::unique_ptr<cuda::AOTCUDABuilder> aot_cuda_builder_;
#endif
  std::vector<ExecSection> exec_sections_;
  CTCache ct_cache_;

  void find_exec_sections();
  enum class INST_TYPE {
    TERMINATOR_WITH_TARGET,
    TERMINATOR,
    NORMAL,
  };
  INST_TYPE is_terminate(InstrType type);
  uint64_t get_branch_target(const RVInstr &inst, uint64_t pc);
  void compile_single_ct_block(const ExecSection &sec, uint64_t offset);
  void compile_ct_cache();
};
