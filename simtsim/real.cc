#include "real.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

#include "aot_helper_registry.h"
#include "aot_softfloat_helper.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"
#include "riscv_aot.h"
#include "simt.h"
#include "wginfo.h"

#ifdef SIMTSIM_REAL_CUDA
#include "real_cuda.h"
#endif

struct SimtsimLoadedDevice {
  SimtsimRealMemory memory;
  SimtsimRealResources resources;
  uint64_t cycle = 0;
  std::atomic<bool> stop_requested{false};
  std::span<const SimtsimRealRegion> regions{};
  std::unique_ptr<uint8_t, decltype(&std::free)> host{nullptr, std::free};
#ifdef SIMTSIM_REAL_CUDA
  std::unique_ptr<cuda::RealDevice> cuda;
#endif
};

namespace {

static_assert(NUM_THREADS == 4);
constexpr uint32_t threads_per_sm = 16 * NUM_THREADS;

static_assert(sizeof(WGInfo) == 0x80 && offsetof(WGInfo, stack_base) == 0x48 &&
              offsetof(WGInfo, printf_buffer) == 0x68);

bool fits(uint64_t address, uint64_t length, uint64_t backing_size) {
  return address <= backing_size && length <= backing_size - address;
}

bool valid_access(const SimtsimRealMemory &memory, uint64_t address,
                  uint32_t width, SimtsimRealAccess access) {
  return fits(address, width, memory.size) &&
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
  Dispatch(SimtsimLoadedDevice &device, SimtsimRealStats &stats)
      : SimtsimRealMemory(device.memory), device(device), stats(stats) {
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

  auto compile(uint64_t pc, uint32_t first_word) {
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
    return result.first;
  }

  int run(uint64_t pc, uint64_t wginfo, uint32_t threads,
          const StackRemapper &remap, SimtsimTrap &trap) {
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
        if (it == cache.end()) {
          if (device.stop_requested.load(std::memory_order_relaxed)) return -1;
          if ((entry & 3) ||
              !valid_access(*this, entry, 4, SIMTSIM_REAL_FETCH)) {
            trap = {entry & 3 ? INSTRUCTION_ADDRESS_MISALIGNED
                              : INSTRUCTION_ACCESS_FAULT,
                    entry, entry};
            return 1;
          }
          it = compile(entry, instruction(entry));
        }
        if (device.stop_requested.load(std::memory_order_relaxed)) return -1;
        const auto &block = it->second;
        w.resume_issue_clock(device.cycle);
        auto result = block.execute(&w);
        stats.native_block_calls++;
        device.cycle = w.minstret();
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

  SimtsimLoadedDevice &device;
  std::unique_ptr<llvm::TargetMachine> target;
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::unordered_map<uint64_t, NativeBlock> cache;
  std::vector<ScheduledWarp> warps;
  SimtsimRealStats &stats;
};

}  // namespace

static SimtsimLoadedDevice *create_device(
    const SimtsimRealMemory *memory, const SimtsimRealResources *resources) {
  if (!resources || memory->size > PTRDIFF_MAX ||
      resources->wginfo_size < sizeof(WGInfo) || (resources->wginfo_addr & 7) ||
      !fits(resources->wginfo_addr, resources->wginfo_size, memory->size) ||
      !fits(resources->local_mem_base, resources->local_mem_size,
            memory->size) ||
      !fits(resources->stack_base,
            uint64_t{threads_per_sm} * resources->stack_bytes_per_thread,
            memory->size))
    return nullptr;
  return new (std::nothrow) SimtsimLoadedDevice{*memory, *resources};
}

SimtsimLoadedDevice *simtsim_create_loaded_device(
    const SimtsimRealMemory *memory, const SimtsimRealResources *resources) {
  if (!memory || !memory->backing ||
      (reinterpret_cast<uintptr_t>(memory->backing) & 7))
    return nullptr;
  return create_device(memory, resources);
}

SimtsimLoadedDevice *simtsim_create_mapped_device(
    uint8_t **backing, uint64_t size, const SimtsimRealResources *resources,
    const SimtsimRealRegion *regions, uint32_t count) try {
  if (!backing || !regions || !count) return nullptr;
  *backing = nullptr;
  SimtsimRealMemory memory{nullptr, size};
  std::unique_ptr<SimtsimLoadedDevice> device(
      create_device(&memory, resources));
  if (!device) return nullptr;
  device->regions = {regions, count};
  for (auto r : device->regions)
    if (!fits(r.base, r.size, size)) return nullptr;
  device->memory.user = device.get();
  device->memory.validate = [](void *user, uint64_t addr, uint32_t width,
                               SimtsimRealAccess access) -> int {
    auto &d = *static_cast<SimtsimLoadedDevice *>(user);
    for (auto r : d.regions)
      if (fits(addr - r.base, width, r.size)) return true;
    return access != SIMTSIM_REAL_FETCH &&
           fits(addr - d.resources.local_mem_base, width,
                d.resources.local_mem_size);
  };

  const char *env = std::getenv("SIMTSIM_CONFIG");
  std::string_view config = env ? env : "";
  if (config.empty() || config == "aot") {
    device->host.reset(static_cast<uint8_t *>(std::calloc(1, size)));
    *backing = device->host.get();
#ifdef SIMTSIM_REAL_CUDA
  } else if (config == "aot,cuda" || config == "cuda,aot") {
    device->cuda = std::make_unique<cuda::RealDevice>();
    *backing = device->cuda->init(size, *resources, device->regions);
#endif
  } else {
    std::fprintf(stderr, "Unsupported REAL SIMTSIM_CONFIG=%s\n", env);
    return nullptr;
  }
  if (!*backing) return nullptr;
  device->memory.backing = *backing;
  return device.release();
} catch (const std::exception &e) {
  std::fprintf(stderr, "SIMTSim device creation failed: %s\n", e.what());
  return nullptr;
}

void simtsim_request_stop(SimtsimLoadedDevice *device) {
  if (!device) return;
  device->stop_requested.store(true, std::memory_order_relaxed);
#ifdef SIMTSIM_REAL_CUDA
  if (device->cuda) device->cuda->stop();
#endif
}

void simtsim_destroy_loaded_device(SimtsimLoadedDevice *device) {
  delete device;
}

SimtsimRunResult simtsim_launch_loaded_kernel(SimtsimLoadedDevice *device,
                                              const SimtsimKernelLaunch *launch,
                                              SimtsimTrap *first_trap,
                                              SimtsimRealStats *stats) {
  if (first_trap) *first_trap = {};
  if (stats) *stats = {};
  if (!device || !launch ||
      device->stop_requested.load(std::memory_order_relaxed))
    return SIMTSIM_RUN_ENGINE_ERROR;
  const auto &resources = device->resources;
  if (!launch->work_dim || launch->work_dim > 3 ||
      launch->local_mem_bytes > resources.local_mem_size)
    return SIMTSIM_RUN_INVALID_GRID;
  WGInfo info{};
  info.dim = launch->work_dim;
  info.num_threads = 1;
  for (unsigned axis = 0; axis < 3; ++axis) {
    const auto extent = launch->local_size[axis];
    if (!launch->num_groups[axis] || !extent ||
        extent > threads_per_sm / info.num_threads)
      return SIMTSIM_RUN_INVALID_GRID;
    info.num_threads *= extent;
    info.local_size[axis] = extent;
    info.num_groups[axis] = launch->num_groups[axis];
    info.global_offset[axis] = launch->global_offset[axis];
  }
  info.trampoline = launch->trampoline_pc;
  info.kargs = launch->args_addr;
  info.stack_base = resources.stack_base;
  info.stack_size = resources.stack_bytes_per_thread;
  info.local_mem_base = resources.local_mem_base;
  info.local_mem_size = launch->local_mem_bytes;
  info.printf_buffer = launch->printf_buffer_addr;
  info.printf_buffer_position = launch->printf_position_addr;
  info.printf_buffer_capacity = launch->printf_capacity;
  StackRemapper remap;
  if (launch->remap_stack) {
    uint64_t length = uint64_t{threads_per_sm} * info.stack_size;
    if (!std::has_single_bit(info.stack_size) || info.stack_size < 8 ||
        (info.stack_base & (length - 1)))
      return SIMTSIM_RUN_ENGINE_ERROR;
    remap.enable = true;
    remap.stack_group_size = threads_per_sm;
    remap.stack_start = info.stack_base;
    remap.stack_end = info.stack_base + length - 1;
    remap.stack_size_per_thread = info.stack_size;
    remap.init();
  }

  try {
    const auto &memory = device->memory;
    if (!valid_access(memory, resources.wginfo_addr, sizeof(info),
                      SIMTSIM_REAL_STORE))
      return SIMTSIM_RUN_ENGINE_ERROR;
#ifdef SIMTSIM_REAL_CUDA
    if (device->cuda)
      return device->cuda->launch(memory, *launch, info, first_trap);
#endif
    SimtsimRealStats unused{};
    Dispatch dispatch(*device, stats ? *stats : unused);
    bool trapped = false;
    int result = execute_loaded_kernel(
        launch->entry_pc, resources.wginfo_addr, memory.backing, memory.size,
        info, 0, GroupOrder::ZFirst, [&](auto entry, auto addr, auto count) {
          SimtsimTrap fault{};
          int rc = dispatch.run(entry, addr, count, remap, fault);
          if (rc > 0 && !trapped) {
            if (first_trap) *first_trap = fault;
            trapped = true;
          }
          return rc;
        });
    if (result < 0) return SIMTSIM_RUN_ENGINE_ERROR;
    return trapped ? SIMTSIM_RUN_GUEST_TRAP : SIMTSIM_RUN_OK;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "SIMTSim kernel execution failed: %s\n", e.what());
    return SIMTSIM_RUN_ENGINE_ERROR;
  }
}
