#include "real.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "aot_helper_registry.h"
#include "aot_softfloat_helper.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"
#include "riscv_aot.h"
#include "simt.h"
#include "wginfo.h"

namespace {

static_assert(NUM_THREADS == 4);
constexpr uint32_t threads_per_sm = 16 * NUM_THREADS;

template <typename T>
T checked(llvm::Expected<T> result) {
  if (!result) throw std::runtime_error(llvm::toString(result.takeError()));
  return std::move(*result);
}

struct NativeBlock {
  AOTFunc execute;
  bool warp_barrier;
};

struct Dispatch;

struct ScheduledWarp : Warp {
  ScheduledWarp() : Warp(nullptr) {}
  const Dispatch *dispatch = nullptr;
  std::optional<bool> warp_barrier;
};

// The highest-priority runnable lane selects the PC. All runnable lanes at
// that PC participate, including lanes with a different priority.
int select_lanes(Warp &warp) {
  int first = -1;
  for (int i = 0; i < NUM_THREADS; ++i) {
    if (!warp.dmask()[i] && !warp.bmask()[i] &&
        (first < 0 || warp.prio(i) > warp.prio(first)))
      first = i;
  }
  if (first < 0) return first;
  uint64_t join = UINT64_MAX;
  for (int i = 0; i < NUM_THREADS; ++i) {
    bool runnable = !warp.dmask()[i] && !warp.bmask()[i];
    warp.amask()[i] = runnable && warp.pc(i) == warp.pc(first);
    if (runnable && warp.pc(i) > warp.pc(first))
      join = std::min(join, warp.pc(i));
  }
  warp.set_join_pc(join);
  return first;
}

struct Dispatch : SimtsimRealMemory {
  Dispatch(const SimtsimRealMemory &memory, uint64_t &clock)
      : SimtsimRealMemory(memory), cycle(clock) {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    llvm::orc::JITTargetMachineBuilder machine(
        llvm::Triple(llvm::sys::getProcessTriple()));
    machine.setCPU("x86-64");
    target = checked(machine.createTargetMachine());
    jit = checked(llvm::orc::LLJITBuilder()
                      .setJITTargetMachineBuilder(std::move(machine))
                      .create());
    register_aot_helpers(*jit);
    llvm::orc::SymbolMap symbols;
    symbols[jit->mangleAndIntern("aot_checked_address")] =
        llvm::orc::ExecutorSymbolDef::fromPtr(&checked_address);
    for (const auto &helper : loaded_fp_helpers())
      symbols[jit->mangleAndIntern(helper.name)] =
          llvm::orc::ExecutorSymbolDef::fromPtr(helper.execute);
    if (auto err = jit->getMainJITDylib().define(
            llvm::orc::absoluteSymbols(std::move(symbols))))
      throw std::runtime_error(llvm::toString(std::move(err)));
    jit->getMainJITDylib().addGenerator(
        checked(llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            jit->getDataLayout().getGlobalPrefix())));
  }

  bool valid_access(uint64_t addr, uint32_t width,
                    SimtsimRealAccess access) const {
    return addr <= size && width <= size - addr &&
           (!validate || validate(user, addr, width, access));
  }

  static uint8_t *checked_address(Warp *w, uint32_t lane, uint64_t addr,
                                  uint32_t width, uint32_t access) {
    const auto &dispatch = *static_cast<ScheduledWarp *>(w)->dispatch;
    uint64_t physical = addr;
    w->remap_stack_addr(&physical);
    const bool misaligned = (addr & (width - 1)) != 0;
    const auto kind = static_cast<SimtsimRealAccess>(access);
    if (!misaligned && dispatch.valid_access(physical, width, kind)) {
      return dispatch.backing + physical;
    }
    if (kind == SIMTSIM_REAL_LOAD) {
      w->mcause() = misaligned ? LOAD_ADDRESS_MISALIGNED : LOAD_ACCESS_FAULT;
    } else {
      w->mcause() =
          misaligned ? STORE_AMO_ADDRESS_MISALIGNED : STORE_AMO_ACCESS_FAULT;
    }
    w->mepc() = w->pc(lane);
    w->mtval() = addr;
    return nullptr;
  }

  uint32_t instruction(uint64_t pc) const {
    uint32_t word;
    std::memcpy(&word, backing + pc, sizeof(word));
    return word;
  }

  const NativeBlock &compile(uint64_t pc, uint32_t first_word) {
    const auto start = std::chrono::steady_clock::now();
    AOTBuilder builder;
    bool warp_barrier = false;
    auto fetch = [&](uint64_t addr, uint32_t &word) {
      if (addr == pc) {
        word = first_word;
      } else {
        if (!valid_access(addr, 4, SIMTSIM_REAL_FETCH)) return false;
        word = instruction(addr);
      }
      return true;
    };
    auto fn = checked(
        builder.compile_loaded_block(*jit, *target, pc, fetch, warp_barrier));
    auto result = cache.emplace(pc, NativeBlock{fn, warp_barrier});
    stats.translation_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count();
    stats.translated_blocks++;
    return result.first->second;
  }

  int run(uint64_t pc, uint64_t wginfo, uint32_t threads,
          const StackRemapper &remap, SimtsimRealTrap &trap) {
    warps.clear();
    warps.resize((uint64_t{threads} + NUM_THREADS - 1) / NUM_THREADS);
    uint64_t tid = 0;
    for (auto &w : warps) {
      w.set_wid(tid / NUM_THREADS);
      w.mscratch() = wginfo;
      w.dispatch = this;
      w.set_stack_remapper(remap);
      for (int i = 0; i < NUM_THREADS; ++i, ++tid) {
        w.pc(i) = pc;
        w.mhartid(i) = tid;
      }
    }
    for (;;) {
      bool progressed = false;
      size_t completed = 0;
      for (auto &w : warps) {
        int lane = select_lanes(w);
        if (lane < 0) {
          if (std::ranges::all_of(w.dmask(), [](auto v) {
                return v != 0;
              })) {
            ++completed;
            continue;
          }
          if (w.warp_barrier.value_or(false)) {
            w.bmask() = w.dmask();
            w.warp_barrier.reset();
            progressed = true;
          }
          continue;
        }
        progressed = true;
        uint64_t entry = w.pc(lane);
        auto it = cache.find(entry);
        if (it == cache.end() &&
            ((entry & 3) || !valid_access(entry, 4, SIMTSIM_REAL_FETCH))) {
          trap = {entry & 3 ? INSTRUCTION_ADDRESS_MISALIGNED
                            : INSTRUCTION_ACCESS_FAULT,
                  entry, entry};
          return 1;
        }
        const auto &block =
            it == cache.end() ? compile(entry, instruction(entry)) : it->second;
        w.resume_issue_clock(cycle);
        auto result = block.execute(&w);
        stats.native_block_calls++;
        cycle = w.minstret();
        if (result.res == ExecResult::State::EXCEPTIONED &&
            w.mcause() != ECALL_FROM_M) {
          trap = {w.mcause(), w.mepc(), w.mtval()};
          return 1;
        }
        if (!w.warp_barrier.has_value() && w.bmask()[lane])
          w.warp_barrier = block.warp_barrier;
      }
      if (!progressed) {
        if (completed == warps.size()) return 0;
        // A whole warp exited before its peers' work-group barrier.
        if (completed) return -1;
        for (auto &w : warps) {
          w.bmask() = w.dmask();
          w.warp_barrier.reset();
        }
      }
    }
  }

  uint64_t &cycle;
  std::unique_ptr<llvm::TargetMachine> target;
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::unordered_map<uint64_t, NativeBlock> cache;
  std::vector<ScheduledWarp> warps;
  SimtsimRealStats stats{};
};

}  // namespace

int simtsim_real_launch_kernel(const SimtsimRealMemory *memory, uint64_t pc,
                               uint64_t slot, const WGInfo *info,
                               int remap_stack, uint64_t *device_cycle,
                               SimtsimRealTrap *trap, SimtsimRealStats *stats) {
  if (!trap) return -1;
  *trap = {};
  if (stats) *stats = {};
  if (!memory || !memory->backing ||
      (reinterpret_cast<uintptr_t>(memory->backing) & 7) ||
      memory->size > PTRDIFF_MAX || !info || !info->dim || info->dim > 3 ||
      (slot & 7) || slot > memory->size ||
      sizeof(*info) > memory->size - slot ||
      (memory->validate && !memory->validate(memory->user, slot, sizeof(*info),
                                             SIMTSIM_REAL_STORE)))
    return -1;
  uint32_t threads = 1;
  for (int i = 0; i < 3; ++i) {
    if (!info->num_groups[i] || !info->local_size[i] ||
        info->local_size[i] > threads_per_sm / threads)
      return -1;
    threads *= info->local_size[i];
  }
  if (threads != info->num_threads) return -1;
  StackRemapper remap;
  if (remap_stack) {
    uint64_t length = uint64_t{threads_per_sm} * info->stack_size;
    if (!std::has_single_bit(info->stack_size) || info->stack_size < 8 ||
        (info->stack_base & (length - 1)))
      return -1;
    remap.enable = true;
    remap.stack_group_size = threads_per_sm;
    remap.stack_start = info->stack_base;
    remap.stack_end = info->stack_base + length - 1;
    remap.stack_size_per_thread = info->stack_size;
    remap.init();
  }
  try {
    uint64_t private_cycle = 0;
    Dispatch dispatch(*memory, device_cycle ? *device_cycle : private_cycle);
    bool trapped = false;
    WGInfo grid = *info;
    std::fill_n(grid.wg_id, 3, 0);
    int result = execute_loaded_kernel(
        pc, slot, memory->backing, memory->size, grid, 0, GroupOrder::ZFirst,
        [&](auto entry, auto addr, auto count) {
          SimtsimRealTrap fault{};
          int rc = dispatch.run(entry, addr, count, remap, fault);
          if (rc > 0 && !trapped) {
            *trap = fault;
            trapped = true;
          }
          return rc;
        });
    if (stats) *stats = dispatch.stats;
    return result;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SIMTSim REAL execution failed: %s\n", e.what());
    return -1;
  }
}
