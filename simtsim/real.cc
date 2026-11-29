#include "real.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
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

// FORMOSA Host ABI v3. Snapshot the caller's packet before touching guest
// memory. The command processor owns completion_token at offset 56.
struct KernelPacket {
  uint16_t header, flags, local_size[3], local_mem_size;
  uint16_t num_groups[3], global_offset[3];
  uint64_t entry, kargs, trampoline, status, completion_token;
};
struct Trap {
  uint64_t mcause, mepc, mtval;
};
struct PrintfMeta {
  uint64_t buffer, position;
  uint32_t capacity, reserved;
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(KernelPacket) == 64 &&
              offsetof(KernelPacket, entry) == 24);
static_assert(sizeof(Trap) == 24 && sizeof(PrintfMeta) == 24);
static_assert(sizeof(WGInfo) == 0x80 && offsetof(WGInfo, stack_base) == 0x48 &&
              offsetof(WGInfo, printf_buffer) == 0x68);

bool valid_access(const SimtsimRealMemory &memory, uint64_t address,
                  uint32_t width, SimtsimRealAccess access) {
  return address <= memory.size && width <= memory.size - address &&
         (!memory.validate ||
          memory.validate(memory.user, address, width, access));
}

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

  static uint8_t *checked_address(Warp *w, uint32_t lane, uint64_t addr,
                                  uint32_t width, uint32_t access) {
    const auto &dispatch = *static_cast<ScheduledWarp *>(w)->dispatch;
    uint64_t physical = addr;
    w->remap_stack_addr(&physical);
    const bool misaligned = (addr & (width - 1)) != 0;
    const auto kind = static_cast<SimtsimRealAccess>(access);
    if (!misaligned && valid_access(dispatch, physical, width, kind)) {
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
        if (!valid_access(*this, addr, 4, SIMTSIM_REAL_FETCH)) return false;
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
          const StackRemapper &remap, Trap &trap) {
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
            ((entry & 3) ||
             !valid_access(*this, entry, 4, SIMTSIM_REAL_FETCH))) {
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

uint16_t run_packet(const KernelPacket &packet, const SimtsimRealMemory &memory,
                    const SimtsimRealResources &resources, uint64_t &clock,
                    Trap &trap, SimtsimRealStats *stats) {
  constexpr uint16_t dimension = 3, printf_meta = 4, stack_remap = 8;
  WGInfo info{};
  info.dim = packet.flags & dimension;
  const uint64_t threads = uint64_t{packet.local_size[0]} *
                           packet.local_size[1] * packet.local_size[2];
  if (!info.dim || (packet.flags & ~(dimension | printf_meta | stack_remap)) ||
      !threads || threads > threads_per_sm ||
      std::ranges::find(packet.num_groups, 0) != std::end(packet.num_groups) ||
      packet.local_mem_size > resources.local_mem_size)
    return SIMTSIM_REAL_BAD_DIMENSION;

  const auto slot = resources.wginfo_addr;
  if (resources.wginfo_size < sizeof(info) || (slot & 7) ||
      !valid_access(memory, slot, sizeof(info), SIMTSIM_REAL_STORE))
    return SIMTSIM_REAL_UNKNOWN_ERROR;
  std::ranges::copy(packet.local_size, info.local_size);
  std::ranges::copy(packet.num_groups, info.num_groups);
  std::ranges::copy(packet.global_offset, info.global_offset);
  info.num_threads = threads;
  info.trampoline = packet.trampoline;
  info.kargs = packet.kargs;
  info.stack_base = resources.stack_base;
  info.stack_size = resources.stack_bytes_per_thread;
  info.local_mem_base = resources.local_mem_base;
  info.local_mem_size = packet.local_mem_size;
  if (packet.flags & printf_meta) {
    PrintfMeta meta;
    if (!valid_access(memory, info.kargs, sizeof(meta), SIMTSIM_REAL_PAYLOAD))
      return SIMTSIM_REAL_UNKNOWN_ERROR;
    std::memcpy(&meta, memory.backing + info.kargs, sizeof(meta));
    info.kargs += sizeof(meta);
    info.printf_buffer = meta.buffer;
    info.printf_buffer_position = meta.position;
    info.printf_buffer_capacity = meta.capacity;
  }

  StackRemapper remap;
  if (packet.flags & stack_remap) {
    uint64_t length = uint64_t{threads_per_sm} * info.stack_size;
    if (!std::has_single_bit(info.stack_size) || info.stack_size < 8 ||
        (info.stack_base & (length - 1)))
      return SIMTSIM_REAL_UNKNOWN_ERROR;
    remap.enable = true;
    remap.stack_group_size = threads_per_sm;
    remap.stack_start = info.stack_base;
    remap.stack_end = info.stack_base + length - 1;
    remap.stack_size_per_thread = info.stack_size;
    remap.init();
  }

  Dispatch dispatch(memory, clock);
  bool trapped = false;
  int result = execute_loaded_kernel(
      packet.entry, slot, memory.backing, memory.size, info, 0,
      GroupOrder::ZFirst, [&](auto entry, auto addr, auto count) {
        Trap fault{};
        int rc = dispatch.run(entry, addr, count, remap, fault);
        if (rc > 0 && !trapped) {
          trap = fault;
          trapped = true;
        }
        return rc;
      });
  if (stats) *stats = dispatch.stats;
  if (result < 0) return SIMTSIM_REAL_UNKNOWN_ERROR;
  return trapped ? SIMTSIM_REAL_EXCEPTION : SIMTSIM_REAL_SUCCESS;
}

}  // namespace

uint16_t simtsim_real_dispatch_packet(const SimtsimRealMemory *memory,
                                      const SimtsimRealResources *resources,
                                      const void *bytes, uint64_t *device_cycle,
                                      SimtsimRealStats *stats) {
  if (stats) *stats = {};
  if (!memory || !memory->backing ||
      (reinterpret_cast<uintptr_t>(memory->backing) & 7) ||
      memory->size > PTRDIFF_MAX || !resources || !bytes)
    return SIMTSIM_REAL_UNKNOWN_ERROR;
  KernelPacket packet;
  std::memcpy(&packet, bytes, sizeof(packet));
  if (packet.header != 1 ||
      (packet.status && !valid_access(*memory, packet.status, sizeof(Trap),
                                      SIMTSIM_REAL_PAYLOAD)))
    return SIMTSIM_REAL_UNKNOWN_ERROR;

  Trap trap{};
  uint64_t private_clock = 0;
  uint16_t result = SIMTSIM_REAL_UNKNOWN_ERROR;
  try {
    result =
        run_packet(packet, *memory, *resources,
                   device_cycle ? *device_cycle : private_clock, trap, stats);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SIMTSim REAL execution failed: %s\n", e.what());
  }
  if (packet.status)
    std::memcpy(memory->backing + packet.status, &trap, sizeof(trap));
  return result;
}
