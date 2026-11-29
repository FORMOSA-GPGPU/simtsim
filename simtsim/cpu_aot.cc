#include "cpu_aot.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

#include "aot_helper_registry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"
#include "riscv_aot.h"
#include "simt.h"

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

struct ScheduledWarp {
  Warp warp{nullptr};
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

}  // namespace

struct SimtsimAotDispatch final : IF_MEM {
  SimtsimAotDispatch(uint8_t *backing, uint64_t size,
                     SimtsimAotValidate validate, void *user, uint64_t *clock)
      : size(size),
        cycle(clock ? *clock : private_cycle),
        validate(validate),
        user(user) {
    dmi = backing;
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
    jit->getMainJITDylib().addGenerator(
        checked(llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            jit->getDataLayout().getGlobalPrefix())));
  }

  bool valid_access(uint64_t addr, uint32_t width,
                    SimtsimAotAccess access) const override {
    return addr <= size && width <= size - addr &&
           (!validate || validate(user, addr, width, access));
  }

  // Generated loads/stores have already checked the address and its access
  // type. memcpy also respects C++ aliasing for a caller-owned byte array.
  template <class T>
  T read(uint64_t addr) const {
    T value;
    std::memcpy(&value, dmi + addr, sizeof(T));
    return value;
  }
  template <class T>
  void write(uint64_t addr, T value) {
    std::memcpy(dmi + addr, &value, sizeof(T));
  }
  int64_t ld(uint64_t a) override { return read<int64_t>(a); }
  int64_t lw(uint64_t a) override { return read<int32_t>(a); }
  int64_t lh(uint64_t a) override { return read<int16_t>(a); }
  int64_t lb(uint64_t a) override { return read<int8_t>(a); }
  uint64_t lwu(uint64_t a) override { return read<uint32_t>(a); }
  uint64_t lhu(uint64_t a) override { return read<uint16_t>(a); }
  uint64_t lbu(uint64_t a) override { return read<uint8_t>(a); }
  void sd(uint64_t a, uint64_t value) override { write(a, value); }
  void sw(uint64_t a, uint32_t value) override { write(a, value); }
  void sh(uint64_t a, uint16_t value) override { write(a, value); }
  void sb(uint64_t a, uint8_t value) override { write(a, value); }

  const NativeBlock &compile(uint64_t pc, uint32_t first_word) {
    const auto start = std::chrono::steady_clock::now();
    AOTBuilder builder;
    bool warp_barrier = false;
    auto fetch = [&](uint64_t addr, uint32_t &word) {
      if (addr == pc) {
        word = first_word;
      } else {
        if (!valid_access(addr, 4, SIMTSIM_AOT_FETCH)) return false;
        word = read<uint32_t>(addr);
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
          const StackRemapper &remap, SimtsimAotTrap &trap) {
    warps.clear();
    warps.resize((uint64_t{threads} + NUM_THREADS - 1) / NUM_THREADS);
    uint64_t tid = 0;
    for (auto &state : warps) {
      auto &w = state.warp;
      w.set_wid(tid / NUM_THREADS);
      w.mscratch() = wginfo;
      w.set_dmem_if(this);
      w.set_imem_if(this);
      w.dmi() = dmi;
      w.set_stack_remapper(remap);
      for (int i = 0; i < NUM_THREADS; ++i, ++tid) {
        w.pc(i) = pc;
        w.mhartid(i) = tid;
        w.bmask()[i] = w.dmask()[i] = tid >= threads;
      }
    }
    for (;;) {
      bool progressed = false;
      size_t completed = 0;
      for (auto &state : warps) {
        auto &w = state.warp;
        int lane = select_lanes(w);
        if (lane < 0) {
          if (std::ranges::all_of(w.dmask(), [](auto v) {
                return v != 0;
              })) {
            ++completed;
            continue;
          }
          if (state.warp_barrier.value_or(false)) {
            w.bmask() = w.dmask();
            state.warp_barrier.reset();
            progressed = true;
          }
          continue;
        }
        progressed = true;
        uint64_t entry = w.pc(lane);
        auto it = cache.find(entry);
        if (it == cache.end() &&
            ((entry & 3) || !valid_access(entry, 4, SIMTSIM_AOT_FETCH))) {
          trap = {entry & 3 ? INSTRUCTION_ADDRESS_MISALIGNED
                            : INSTRUCTION_ACCESS_FAULT,
                  entry, entry};
          return 1;
        }
        const auto &block = it == cache.end()
                                ? compile(entry, read<uint32_t>(entry))
                                : it->second;
        w.resume_issue_clock(cycle);
        auto result = block.execute(&w);
        stats.native_block_calls++;
        cycle = w.minstret();
        if (result.res == ExecResult::State::EXCEPTIONED &&
            w.mcause() != ECALL_FROM_M) {
          trap = {w.mcause(), w.mepc(), w.mtval()};
          return 1;
        }
        if (!state.warp_barrier.has_value() && w.bmask()[lane])
          state.warp_barrier = block.warp_barrier;
      }
      if (!progressed) {
        if (completed == warps.size()) return 0;
        // A whole warp exited before its peers' work-group barrier.
        if (completed) return -1;
        for (auto &state : warps) {
          state.warp.bmask() = state.warp.dmask();
          state.warp_barrier.reset();
        }
      }
    }
  }

  uint64_t size, private_cycle = 0;
  uint64_t &cycle;
  SimtsimAotValidate validate;
  void *user;
  std::unique_ptr<llvm::TargetMachine> target;
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::unordered_map<uint64_t, NativeBlock> cache;
  std::vector<ScheduledWarp> warps;
  SimtsimAotStats stats{};
};

SimtsimAotDispatch *simtsim_aot_create(uint8_t *backing, uint64_t size,
                                       SimtsimAotValidate validate,
                                       void *user) {
  return simtsim_aot_create_with_clock(backing, size, validate, user, nullptr);
}

SimtsimAotDispatch *simtsim_aot_create_with_clock(uint8_t *backing,
                                                  uint64_t size,
                                                  SimtsimAotValidate validate,
                                                  void *user,
                                                  uint64_t *device_cycle) {
  if (!backing || (reinterpret_cast<uintptr_t>(backing) & 7) || !size ||
      size > PTRDIFF_MAX)
    return nullptr;
  try {
    return new SimtsimAotDispatch(backing, size, validate, user, device_cycle);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SIMTSim AOT initialization failed: %s\n", e.what());
    return nullptr;
  }
}

void simtsim_aot_destroy(SimtsimAotDispatch *dispatch) { delete dispatch; }

int simtsim_aot_run_workgroup(SimtsimAotDispatch *dispatch, uint64_t pc,
                              uint64_t wginfo, uint32_t threads,
                              uint64_t stack_base,
                              uint32_t stack_bytes_per_thread,
                              SimtsimAotTrap *trap) {
  if (!dispatch || !threads || threads > threads_per_sm || !trap) return -1;
  *trap = {};
  StackRemapper remap;
  if (stack_bytes_per_thread) {
    uint64_t length = uint64_t{threads_per_sm} * stack_bytes_per_thread;
    if (!std::has_single_bit(stack_bytes_per_thread) ||
        stack_bytes_per_thread < 8 || (stack_base & (length - 1)))
      return -1;
    remap.enable = true;
    remap.stack_group_size = threads_per_sm;
    remap.stack_start = stack_base;
    remap.stack_end = stack_base + length - 1;
    remap.stack_size_per_thread = stack_bytes_per_thread;
    remap.init();
  }
  try {
    return dispatch->run(pc, wginfo, threads, remap, *trap);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SIMTSim AOT execution failed: %s\n", e.what());
    return -1;
  }
}

SimtsimAotStats simtsim_aot_stats(const SimtsimAotDispatch *dispatch) {
  return dispatch ? dispatch->stats : SimtsimAotStats{};
}
