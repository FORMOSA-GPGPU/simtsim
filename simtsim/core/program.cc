#include "program.h"

#include <fmt/core.h>

#include <chrono>
#include <cstdint>
#include <elfio/elfio.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "decode.h"
#include "instr.h"
#include "riscv_defs.h"

static std::optional<uint64_t> get_sym_addr(const ELFIO::elfio &reader_,
                                            const std::string &name) {
  for (const auto &sec : reader_.sections) {
    if (sec->get_type() != ELFIO::SHT_SYMTAB) continue;
    ELFIO::const_symbol_section_accessor symbols(reader_, sec.get());
    ELFIO::Elf64_Addr value = 0;
    ELFIO::Elf_Xword size = 0;
    unsigned char bind = 0;
    unsigned char type = 0;
    ELFIO::Elf_Half section_index = 0;
    unsigned char other = 0;
    if (symbols.get_symbol(name, value, size, bind, type, section_index,
                           other)) {
      return value;
    }
  }
  return std::nullopt;
}

Program::Program(const std::string &file, int ct, int aot, int simd, int cuda,
                 int bench, int sremap, int gfx)
    : name_(file) {
  if (!reader_.load(file)) {
    fmt::print("Can't find or process ELF file {}", file);
    abort();
  }
  find_exec_sections();
  if (ct) {
    compile_ct_cache();
  }
  if (aot && simd) {
#ifdef USCSIM_SIMD
    aot_simd_builder_ = std::make_unique<AOTSIMDBuilder>(sremap);
    auto t0 = std::chrono::high_resolution_clock::now();
    aot_simd_builder_->translate(exec_sections_);
    auto t1 = std::chrono::high_resolution_clock::now();
    aot_simd_builder_->finalize();
    auto t2 = std::chrono::high_resolution_clock::now();
    if (bench) {
      fmt::print("translation_time_ir:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                     .count());
      fmt::print("translation_time_codegen:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1)
                     .count());
    }
#endif
  }
#ifdef SIMTSIM_CUDA
  else if (aot && cuda) {
    aot_cuda_builder_ = std::make_unique<cuda::AOTCUDABuilder>(sremap, gfx);
    auto t0 = std::chrono::high_resolution_clock::now();
    aot_cuda_builder_->translate(exec_sections_);
    auto t1 = std::chrono::high_resolution_clock::now();
    aot_cuda_builder_->finalize();
    auto t2 = std::chrono::high_resolution_clock::now();
    if (bench) {
      fmt::print("translation_time_ir:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                     .count());
      fmt::print("translation_time_codegen:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1)
                     .count());
    }
  }
#endif
  else if (aot) {
    aot_builder_ = std::make_unique<AOTBuilder>();
    auto t0 = std::chrono::high_resolution_clock::now();
    aot_builder_->translate(exec_sections_);
    auto t1 = std::chrono::high_resolution_clock::now();
    aot_builder_->finalize();
    auto t2 = std::chrono::high_resolution_clock::now();
    if (bench) {
      fmt::print("translation_time_ir:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                     .count());
      fmt::print("translation_time_codegen:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1)
                     .count());
    }
  }
}

std::string Program::get_name() const { return name_; }

ELFIO::elfio &Program::get_reader() { return reader_; }

uint64_t Program::get_entry() const { return reader_.get_entry(); }

uint64_t Program::find_sym_addr(const std::string &name) const {
  auto tmp = get_sym_addr(reader_, name);
  if (tmp) {
    return *tmp;
  }
  return -1;
}

void Program::find_exec_sections() {
  for (const auto &sec : reader_.sections) {
    if (!(sec->get_flags() & ELFIO::SHF_EXECINSTR)) {
      continue;
    }
    const char *data = sec->get_data();
    ELFIO::Elf_Xword size = sec->get_size();
    ELFIO::Elf64_Addr addr = sec->get_address();
    exec_sections_.emplace_back(ExecSection{addr, size, data});
  }
}

Program::INST_TYPE Program::is_terminate(InstrType type) {
  switch (type) {
    default:
      return INST_TYPE::NORMAL;
    case JAL:
    case BEQ:
    case BNE:
    case BLT:
    case BGE:
    case BLTU:
    case BGEU:
      return INST_TYPE::TERMINATOR_WITH_TARGET;
    case ECALL:
    case EBREAK:
    case FSA_BAR:
    case JALR:
      return INST_TYPE::TERMINATOR;
  }
}

uint64_t Program::get_branch_target(const RVInstr &inst, uint64_t pc) {
  switch (inst.type()) {
    default:
      fmt::print(
          "Non-terminating-with-target instruction should not go here\n");
      __builtin_unreachable();
    case JAL:
    case BEQ:
    case BNE:
    case BLT:
    case BGE:
    case BLTU:
    case BGEU:
      return pc + inst.simm();
  }
}

void Program::compile_single_ct_block(const ExecSection &sec, uint64_t offset) {
  if (ct_cache_.count(sec.addr + offset)) {
    return;
  }

  CTBlock block;
  RVInstr inst;
  uint64_t curr_offset = offset;
  block.addr = sec.addr + curr_offset;
  while (curr_offset < sec.size) {
    uint32_t word = *reinterpret_cast<const uint32_t *>(&sec.data[curr_offset]);
    decode(&inst, word);
    block.inst.push_back(inst);
    block.func.push_back(exec_table[inst.type()]);

    auto type = is_terminate(inst.type());

    switch (type) {
      case INST_TYPE::TERMINATOR_WITH_TARGET: {
        uint64_t target = get_branch_target(inst, sec.addr + curr_offset);
        ct_cache_[block.addr] = block;
        compile_single_ct_block(sec, target);
        return;
      }
      case INST_TYPE::TERMINATOR:
        ct_cache_[block.addr] = block;
        return;
      default:
        break;
    }
    curr_offset += 4;
  }
  fmt::print("Malformed elf, last instruction is not a terminator\n");
  __builtin_unreachable();
}

void Program::compile_ct_cache() {
  CTBlock block;
  for (const auto &sec : exec_sections_) {
    RVInstr inst;
    uint64_t curr_offset = 0;
    block.inst.clear();
    block.func.clear();
    block.addr = sec.addr;
    while (curr_offset < sec.size) {
      uint32_t word =
          *reinterpret_cast<const uint32_t *>(&sec.data[curr_offset]);
      decode(&inst, word);
      block.inst.push_back(inst);
      block.func.push_back(exec_table[inst.type()]);
      auto type = is_terminate(inst.type());

      switch (type) {
        case INST_TYPE::TERMINATOR_WITH_TARGET: {
          uint64_t target = get_branch_target(inst, sec.addr + curr_offset);
          compile_single_ct_block(sec, target);
        }
        case INST_TYPE::TERMINATOR:
          ct_cache_[block.addr] = block;
          block.inst.clear();
          block.func.clear();
          block.addr = sec.addr + curr_offset + 4;
          break;
        default:
          break;
      }

      curr_offset += 4;
    }

    ct_cache_[block.addr] = block;
  }
  return;
}

void Program::print_ct_cache() const {
  for (const auto &block : ct_cache_) {
    block.second.print();
  }
}

void CTBlock::print() const {
  fmt::print("{:0x}:\n", addr);
  uint64_t offset = 0;
  for (const auto &inst : inst) {
    fmt::print("  {:0x}: {:08x}\n", addr + offset, inst.inst());
    offset += 4;
  }
}

const CTCache &Program::get_ct_cache() const { return ct_cache_; }

const AOTCache &Program::get_aot_cache() const {
#ifdef USCSIM_SIMD
  if (aot_simd_builder_) {
    return aot_simd_builder_->get_aot_cache();
  }
#endif
  return aot_builder_->get_aot_cache();
}

std::string Program::get_ptx_code() const {
#ifdef SIMTSIM_CUDA
  return aot_cuda_builder_->get_ptx_code();
#else
  return "";
#endif
}

void Program::print_opt_aot_module() const {
  if (aot_builder_) {
    fmt::print("{}", aot_builder_->get_opt_ir());
  }
#ifdef USCSIM_SIMD
  else if (aot_simd_builder_) {
    fmt::print("{}", aot_simd_builder_->get_opt_ir());
  }
#endif
#ifdef SIMTSIM_CUDA
  else if (aot_cuda_builder_) {
    fmt::print("{}", aot_cuda_builder_->get_opt_ir());
  }
#endif
}

void Program::print_unopt_aot_module() const {
  if (aot_builder_) {
    fmt::print("{}", aot_builder_->get_unopt_ir());
  }
#ifdef USCSIM_SIMD
  else if (aot_simd_builder_) {
    fmt::print("{}", aot_simd_builder_->get_unopt_ir());
  }
#endif
#ifdef SIMTSIM_CUDA
  else if (aot_cuda_builder_) {
    fmt::print("{}", aot_cuda_builder_->get_unopt_ir());
  }
#endif
}

void Program::print_opt_aot_asm() const {
#ifdef USCSIM_SIMD
  if (aot_simd_builder_) {
    fmt::print("{}", aot_simd_builder_->get_opt_asm());
  }
#endif
#ifdef SIMTSIM_CUDA
  if (aot_cuda_builder_) {
    fmt::print("{}", aot_cuda_builder_->get_ptx_code());
  }
#endif
}
