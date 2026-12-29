#include <simtsim/real.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <latch>
#include <memory>
#include <thread>

namespace {
constexpr uint32_t entry = 0x100, args = 0x200, slot = 0x40;
constexpr uint32_t info = 0x340020f3;   // csrr x1, mscratch
constexpr uint32_t kargs = 0x0400b083;  // ld x1, WGInfo.kargs(x1)
constexpr uint32_t ecall = 0x73;

void expect(const char *what, uint64_t got, uint64_t wanted) {
  if (got == wanted) return;
  std::fprintf(stderr, "%s: got 0x%llx, expected 0x%llx\n", what,
               static_cast<unsigned long long>(got),
               static_cast<unsigned long long>(wanted));
  std::exit(EXIT_FAILURE);
}

struct Kernel {
  explicit Kernel(decltype(SimtsimRealMemory::validate) validate = nullptr,
                  void *user = nullptr) {
    SimtsimRealMemory memory{reinterpret_cast<uint8_t *>(image.data()),
                             sizeof(image), validate, user};
    SimtsimRealResources resources{slot, 128, 0, 0, 0, 0};
    device.reset(simtsim_create_loaded_device(&memory, &resources));
    expect("create device", device != nullptr, true);
  }
  void upload(uint32_t pc, std::initializer_list<uint32_t> words) {
    std::copy(words.begin(), words.end(), image.begin() + pc / 4);
  }
  SimtsimRunResult launch() {
    return simtsim_launch_loaded_kernel(device.get(), &grid, &trap, &stats);
  }
  alignas(8) std::array<uint32_t, 256> image{};
  SimtsimKernelLaunch grid{.entry_pc = entry,
                           .work_dim = 1,
                           .num_groups = {1, 1, 1},
                           .local_size = {1, 1, 1},
                           .args_addr = args};
  SimtsimTrap trap{};
  SimtsimRealStats stats{};
  std::unique_ptr<SimtsimLoadedDevice, decltype(&simtsim_destroy_loaded_device)>
      device{nullptr, simtsim_destroy_loaded_device};
};

void test_mapped_device() {
  constexpr uint32_t size = 0x400 + 128 * 128;
  constexpr SimtsimRealRegion region{entry, size - entry};
  SimtsimRealResources resources{0x400, size - 0x400, 0, 0, 0, 0};
  uint8_t *memory = nullptr;
  auto *device =
      simtsim_create_mapped_device(&memory, size, &resources, &region, 1);
  expect("create mapped device", device != nullptr, true);
  // Each lane atomically adds its group ID to args, across two batches.
  uint32_t sum = 0;
  std::memcpy(memory + args, &sum, sizeof(sum));
  uint32_t code[] = {info, 0x0040a103, kargs, 0x0020a02f, ecall};
  std::memcpy(memory + entry, code, sizeof(code));
  SimtsimKernelLaunch grid{.entry_pc = entry,
                           .work_dim = 1,
                           .num_groups = {131, 1, 1},
                           .local_size = {4, 1, 1},
                           .args_addr = args};
  SimtsimTrap trap{};
  auto launch = [&] {
    return simtsim_launch_loaded_kernel(device, &grid, &trap, nullptr);
  };
  expect("mapped launch", launch(), SIMTSIM_RUN_OK);
  std::memcpy(&sum, memory + args, sizeof(sum));
  expect("group IDs across slot reuse", sum, 4 * 130 * 131 / 2);
  grid.num_groups[0] = 1;
  grid.args_addr = 0;
  expect("denied write", launch(), SIMTSIM_RUN_GUEST_TRAP);
  expect("store access fault", trap.mcause, 7);
  // Only hart 0 faults at 0xfc. No hart may add to args after fsa.bar.
  uint32_t group[] = {0xf14020f3, 0x00209093, 0x0fc0a103, 0x102b,
                      0x20000113, 0x0011202f, ecall};
  std::memcpy(memory + entry, group, sizeof(group));
  std::memset(memory + args, 0, sizeof(sum));
  expect("group trap", launch(), SIMTSIM_RUN_GUEST_TRAP);
  expect("load access fault", trap.mcause, 5);
  std::memcpy(&sum, memory + args, sizeof(sum));
  expect("no writes after trap", sum, 0);

  uint32_t branch[] = {0x00001163, ecall};  // bne x0, x0, +2
  std::memcpy(memory + entry, branch, sizeof(branch));
  expect("untaken misaligned branch", launch(), SIMTSIM_RUN_OK);
  // JAL, JALR (low bit cleared), and taken BEQ all target entry + 2.
  for (uint32_t jump : {0x0020006fu, 0x10300067u, 0x00000163u}) {
    std::memcpy(memory + entry, &jump, sizeof(jump));
    expect("misaligned target", launch(), SIMTSIM_RUN_GUEST_TRAP);
    expect("instruction address misaligned", trap.mcause, 0);
    expect("jump PC", trap.mepc, entry);
    expect("jump target", trap.mtval, entry + 2);
  }

  // Call a clock reader through AUIPC/JALR. Its entry has no direct branch.
  uint32_t call[] = {0x00000097, 0x00c080e7, ecall, 0xc0002173, 0x00008067};
  std::memcpy(memory + entry, call, sizeof(call));
  expect("PC-relative call to rdcycle", launch(), SIMTSIM_RUN_OK);
  // RV64 SLLI permits shamt[5] but reserves bit 26.
  uint32_t shift[] = {0x02001093, ecall};
  std::memcpy(memory + entry, shift, sizeof(shift));
  expect("slli by 32", launch(), SIMTSIM_RUN_OK);
  shift[0] = 0x04001093;
  std::memcpy(memory + entry, shift, sizeof(shift));
  expect("reserved slli", launch(), SIMTSIM_RUN_GUEST_TRAP);
  expect("reserved slli cause", trap.mcause, 2);
  expect("reserved slli pc", trap.mepc, entry);
  expect("reserved slli encoding", trap.mtval, shift[0]);
  std::memset(memory + entry, 0xff, sizeof(uint32_t));
  expect("unsupported opcode", launch(), SIMTSIM_RUN_GUEST_TRAP);
  expect("illegal instruction", trap.mcause, 2);
  simtsim_destroy_loaded_device(device);
}

void test_code_lifetime() {
  Kernel k;
  constexpr uint32_t target = 0x300;
  k.image[args / 4] = target;
  k.upload(entry, {info, kargs, 0x0000a103, 0x00010067});  // lw target; jalr x2
  k.upload(target, {0x02500113, 0x0020a223, ecall});       // args[1] = 37
  expect("indirect launch", k.launch(), SIMTSIM_RUN_OK);
  expect("kernel wrote caller's memory", k.image[args / 4 + 1], 37);
  const auto first = k.stats;
  expect("compiled indirect target", first.translated_blocks >= 2, true);
  k.grid.num_groups[0] = 2;
  expect("two groups", k.launch(), SIMTSIM_RUN_OK);
  expect("cache shared by groups", k.stats.translated_blocks,
         first.translated_blocks);
  expect("both groups executed", k.stats.native_block_calls,
         2 * first.native_block_calls);
  k.image[target / 4] = 0x05f00113;  // addi x2, zero, 95
  expect("reloaded launch", k.launch(), SIMTSIM_RUN_OK);
  expect("fresh code at same address", k.image[args / 4 + 1], 95);
}

void test_request_stop() {
  Kernel idle;
  idle.upload(entry, {ecall});
  simtsim_request_stop(idle.device.get());
  expect("stop before first launch", idle.launch(), SIMTSIM_RUN_ENGINE_ERROR);
  expect("no translation after stop", idle.stats.translated_blocks, 0);

  struct Progress {
    unsigned loads = 0;
    std::latch cached{1};
  } progress;
  Kernel k(
      [](void *user, uint64_t, uint32_t, SimtsimRealAccess access) -> int {
        auto &p = *static_cast<Progress *>(user);
        // Four lanes load once per iteration. The fifth load proves a cache
        // hit.
        if (access == SIMTSIM_REAL_LOAD && ++p.loads == 5)
          p.cached.count_down();
        return 1;
      },
      &progress);
  k.upload(entry, {0x00002103, 0xffdff06f});  // loop: lw x2, 0(x0); j loop
  std::thread worker([&] {
    expect("stop running kernel", k.launch(), SIMTSIM_RUN_ENGINE_ERROR);
  });
  progress.cached.wait();
  simtsim_request_stop(k.device.get());
  worker.join();
  expect("one cached loop", k.stats.translated_blocks, 1);
  expect("loop executed repeatedly", k.stats.native_block_calls >= 2, true);
  expect("no guest trap", k.trap.mcause | k.trap.mepc | k.trap.mtval, 0);
  simtsim_request_stop(k.device.get());
  expect("stop persists", k.launch(), SIMTSIM_RUN_ENGINE_ERROR);
  expect("no blocks called after stop", k.stats.native_block_calls, 0);
}

void test_partial_warp_trap() {
  Kernel k(
      [](void *, uint64_t addr, uint32_t, SimtsimRealAccess access) -> int {
        return !(addr == args && access == SIMTSIM_REAL_STORE);
      });
  // One logical thread. Hart 0 skips the store; a padding hart attempts it.
  k.upload(entry, {info, kargs, 0xf1402173, 0x00010463, 0x0000a023, ecall});
  k.image[args / 4] = 37;
  expect("denied store by padding hart", k.launch(), SIMTSIM_RUN_GUEST_TRAP);
  expect("store access fault", k.trap.mcause, 7);
  expect("faulting PC", k.trap.mepc, entry + 16);
  expect("guest address", k.trap.mtval, args);
  expect("denied store has no effect", k.image[args / 4], 37);

  k.grid.local_size[0] = 0;
  expect("empty group", k.launch(), SIMTSIM_RUN_INVALID_GRID);
  expect("stale trap cleared", k.trap.mcause | k.trap.mepc | k.trap.mtval, 0);
  expect("stats cleared",
         k.stats.translated_blocks | k.stats.native_block_calls |
             k.stats.translation_ns,
         0);
}

void test_trap_then_engine_error() {
  Kernel k;
  // Group 0 traps. In group 1 warp 0 exits while its peer waits at a barrier.
  k.upload(entry,
           {info, 0x0040a183, 0x00019463, 0xffffffff,  // if (!wg_id.x) illegal
            0xfc0022f3, 0x00028463, 0x102b, ecall});   // if (xwid) fsa.bar
  k.grid.local_size[0] = 8;
  k.grid.num_groups[0] = 3;
  expect("engine error stops grid", k.launch(), SIMTSIM_RUN_ENGINE_ERROR);
  expect("first trap survives engine error", k.trap.mepc, entry + 12);
  expect("illegal instruction", k.trap.mcause, 2);
  expect("group 2 never started", k.image[slot / 4 + 1], 1);
}

void test_device_clock() {
  Kernel first, second;
  auto read_clock = [](Kernel &k) {
    k.upload(entry,
             {info, kargs, 0xc0002173, 0x0020a023, ecall});  // sw cycle, (x1)
    expect("read clock", k.launch(), SIMTSIM_RUN_OK);
    return k.image[args / 4];
  };
  const auto cold = read_clock(first);
  expect("same device advances", read_clock(first) > cold, true);
  expect("second device starts cold", read_clock(second), cold);
}

void test_arithmetic_edges() {
  Kernel k;
  k.upload(entry,
           {info, kargs, 0x80000137, 0xfff00193,  // x2 = INT32_MIN, x3 = -1
            0x0231423b, 0x0040a023,               // divw; sw quotient, 0(x1)
            0x0231623b, 0x0040a223,               // remw; sw remainder, 4(x1)
            0x3f800137, 0x338001b7, 0x0021d073,  // 1.0f, half an ulp, frm = RUP
            0x00317253, 0x0040a423,              // fadd.s dyn; sw sum, 8(x1)
            0x00102273, 0x0040a623, ecall});     // frflags; sw flags, 12(x1)
  k.image[args / 4 + 1] = 1;
  expect("arithmetic launch", k.launch(), SIMTSIM_RUN_OK);
  expect("signed division overflow", k.image[args / 4], 0x80000000u);
  expect("signed remainder overflow", k.image[args / 4 + 1], 0);
  expect("round upward", k.image[args / 4 + 2], 0x3f800001);
  expect("inexact flag", k.image[args / 4 + 3], 1);
}
}  // namespace

int main() {
  test_mapped_device();
  test_code_lifetime();
  test_request_stop();
  test_partial_warp_trap();
  test_trap_then_engine_error();
  test_device_clock();
  test_arithmetic_edges();
}
