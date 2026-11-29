#include <simtsim/cpu_aot.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr uint32_t entry = 0x100;
constexpr uint32_t data = 0x600;
constexpr uint32_t ecall = 0x73;
constexpr uint32_t barrier = 0x102b;  // fsa.bar 0, 0

// Word-aligned backing shared directly by the caller and the execution engine.
using Image = std::array<uint32_t, 3 * 1024>;
using Dispatch =
    std::unique_ptr<SimtsimAotDispatch, decltype(&simtsim_aot_destroy)>;

void expect(const char *what, uint64_t got, uint64_t wanted) {
  if (got == wanted) return;
  std::fprintf(stderr, "%s: got 0x%llx, expected 0x%llx\n", what,
               static_cast<unsigned long long>(got),
               static_cast<unsigned long long>(wanted));
  std::exit(EXIT_FAILURE);
}

Dispatch create(Image &image, SimtsimAotValidate validate = nullptr,
                void *user = nullptr) {
  Dispatch dispatch(
      simtsim_aot_create(reinterpret_cast<uint8_t *>(image.data()),
                         sizeof(image), validate, user),
      simtsim_aot_destroy);
  expect("create", dispatch != nullptr, true);
  return dispatch;
}

void run(const Dispatch &d, unsigned threads = 1) {
  SimtsimAotTrap trap{};
  const int status =
      simtsim_aot_run_workgroup(d.get(), entry, data, threads, 0, 0, &trap);
  if (status != 0) {
    std::fprintf(stderr, "trap cause %llu at 0x%llx, value 0x%llx\n",
                 static_cast<unsigned long long>(trap.mcause),
                 static_cast<unsigned long long>(trap.mepc),
                 static_cast<unsigned long long>(trap.mtval));
  }
  expect("work-group status", status, 0);
}

void upload(Image &image, uint32_t pc, const std::vector<uint32_t> &words) {
  std::copy(words.begin(), words.end(), image.begin() + pc / 4);
}

constexpr uint32_t addi(unsigned rd, unsigned rs, unsigned imm) {
  return (imm << 20) | (rs << 15) | (rd << 7) | 0x13;
}
constexpr uint32_t csr(unsigned id, unsigned funct3, unsigned rd, unsigned rs) {
  return (id << 20) | (rs << 15) | (funct3 << 12) | (rd << 7) | 0x73;
}
constexpr uint32_t sw(unsigned src, unsigned base, unsigned offset = 0) {
  return ((offset >> 5) << 25) | (src << 20) | (base << 15) | (2 << 12) |
         ((offset & 31) << 7) | 0x23;
}
constexpr uint32_t info = csr(0x340, 2, 1, 0);  // csrr x1, mscratch
constexpr uint32_t lw = 0x0000a103;             // lw x2, 0(x1)
constexpr uint32_t amoadd = 0x0020a1af;         // amoadd.w x3, x2, (x1)

void test_code_lifetime() {
  alignas(8) Image mem{};
  upload(mem, entry, {info, lw, 0x00010067});  // jalr zero, 0(x2)
  constexpr uint32_t target = 0x300;
  mem[data / 4] = target;
  upload(mem, target, {addi(2, 0, 37), sw(2, 1, 4), ecall});
  auto dispatch = create(mem);
  run(dispatch);
  expect("indirect target result", mem[data / 4 + 1], 37);
  const auto first = simtsim_aot_stats(dispatch.get());
  expect("translated indirect target", first.translated_blocks >= 2, true);
  expect("native execution", first.native_block_calls >= 2, true);
  mem[data / 4 + 1] = 0;
  run(dispatch);
  const auto second = simtsim_aot_stats(dispatch.get());
  expect("cached work-group result", mem[data / 4 + 1], 37);
  expect("cache reused across work-groups", second.translated_blocks,
         first.translated_blocks);
  expect("cached native code called",
         second.native_block_calls > first.native_block_calls, true);
  dispatch.reset();
  mem[target / 4] = addi(2, 0, 95);
  dispatch = create(mem);
  run(dispatch);
  expect("reloaded indirect target result", mem[data / 4 + 1], 95);
}

void test_work_items() {
  alignas(8) Image mem{};
  constexpr unsigned threads = 6;
  constexpr unsigned stride = 64;
  constexpr std::array<unsigned, 13> ids{0xbd0, 0xbd1, 0xbd2, 0xbc0, 0xbf0,
                                         0xbf1, 0xbf2, 0xbf4, 0xbf5, 0xbf6,
                                         0xbf8, 0xbf9, 0xbfa};
  std::vector<uint32_t> words{
      info,       csr(0xf14, 2, 5, 0), csr(0xfd0, 2, 6, 0),
      0x00629393,  // slli x7, x5, 6       (thread's result row)
      0x007083b3,  // add x7, x1, x7
  };
  for (unsigned i = 0; i < ids.size(); ++i) {
    // Only lane 0 writes the ten warp-wide registers. Every active lane
    // must see that lane's value after the work-group barrier.
    if (i == 3) words.push_back(0x04031a63);  // bne x6, zero, .+84
    words.push_back(addi(9, 5, i + 1));
    words.push_back(csr(ids[i], 1, 0, 9));
  }
  words.push_back(barrier);
  for (unsigned i = 0; i < ids.size(); ++i) {
    words.push_back(csr(ids[i], 2, 9, 0));
    words.push_back(sw(9, 7, 4 * i));
  }
  words.push_back(csr(0xfe0, 2, 9, 0));
  words.push_back(sw(9, 7, 4 * ids.size()));
  words.push_back(ecall);
  upload(mem, entry, words);
  mem[(data + threads * stride) / 4] = 0xfeed;
  run(create(mem), threads);
  for (unsigned tid = 0; tid < threads; ++tid) {
    const auto row = (data + tid * stride) / 4;
    for (unsigned i = 0; i < ids.size(); ++i) {
      const unsigned writer = i < 3 ? tid : tid - tid % 4;
      expect("work-item CSR", mem[row + i], writer + i + 1);
    }
    expect("hardware lanes in partial warp", mem[row + ids.size()], 4);
  }
  expect("inactive tail lane", mem[(data + threads * stride) / 4], 0xfeed);
}

void test_atomic_barrier_clock() {
  alignas(8) Image mem{};
  upload(mem, entry,
         {info, csr(0xc00, 2, 5, 0), addi(2, 0, 1), amoadd, barrier,
          0x0330000f,  // fence rw, rw
          lw, csr(0xf14, 2, 7, 0),
          0x00339393,  // slli x7, x7, 3
          0x007083b3,  // add x7, x1, x7
          sw(2, 7, 4), csr(0xc00, 2, 6, 0),
          0x0062b333,  // sltu x6, x5, x6
          sw(6, 7, 8), csr(0xb02, 2, 6, 0), sw(6, 7, 128), ecall});
  run(create(mem), 6);
  expect("atomic increments", mem[data / 4], 6);
  const auto retired = mem[(data + 128) / 4];
  expect("warp retired instructions", retired > 0, true);
  for (unsigned tid = 0; tid < 6; ++tid) {
    expect("barrier visibility", mem[data / 4 + 1 + 2 * tid], 6);
    expect("advancing guest cycle", mem[data / 4 + 2 + 2 * tid], 1);
    expect("per-warp minstret", mem[(data + 128 + 8 * tid) / 4], retired);
  }

  constexpr uint32_t cas = 0x2820a1af;  // amocas.w x3, x2, (x1)
  mem[data / 4] = 7;
  upload(mem, entry,
         {info, addi(3, 0, 7), addi(2, 0, 9), cas, sw(3, 1, 4), addi(3, 0, 8),
          addi(2, 0, 11), cas, sw(3, 1, 8), ecall});
  run(create(mem));
  expect("matching AMOCAS previous value", mem[data / 4 + 1], 7);
  expect("nonmatching AMOCAS previous value", mem[data / 4 + 2], 9);
  expect("nonmatching AMOCAS preserves stored value", mem[data / 4], 9);
}

void test_stack_remap() {
  constexpr uint32_t stack = 0x1000;
  constexpr uint32_t slots = 64;
  constexpr uint32_t per_thread = 64;
  constexpr uint32_t end = stack + slots * per_thread;
  alignas(8) Image mem{};
  upload(mem, entry,
         {info, csr(0xf14, 2, 2, 0),
          0x00611193,  // slli x3, x2, 6 (64-byte private stack per lane)
          0x003080b3,  // add x1, x1, x3
          addi(2, 2, 1), sw(2, 1, 8), ecall});
  auto dispatch = create(mem);
  SimtsimAotTrap trap{};
  auto launch = [&](uint32_t pointer, uint32_t threads, uint32_t stack_bytes) {
    expect("stack write",
           simtsim_aot_run_workgroup(dispatch.get(), entry, pointer, threads,
                                     stack, stack_bytes, &trap),
           0);
  };
  launch(stack, slots, per_thread);
  // The second 8-byte elements of all 64 private stacks fill a 512-byte row.
  for (unsigned tid = 0; tid < slots; ++tid) {
    expect("interleaved stack word", mem[(stack + 512 + 8 * tid) / 4], tid + 1);
  }
  // One active work-item explicitly addresses the final slot of the window.
  // The lookup and transpose still use the full core geometry.
  constexpr uint32_t last_slot = end - per_thread;
  launch(last_slot, 1, per_thread);
  expect("last slot with one active work-item",
         mem[(stack + 512 + 8 * (slots - 1)) / 4], 1);
  expect("original last-slot address untouched", mem[(last_slot + 8) / 4], 0);
  launch(end, 1, per_thread);
  expect("past stack window", mem[(end + 8) / 4], 1);
  launch(stack, slots, 0);
  for (unsigned tid = 0; tid < slots; ++tid) {
    expect("disabled remap in next work-group",
           mem[(stack + per_thread * tid + 8) / 4], tid + 1);
  }
}

void test_division_edges() {
  alignas(8) Image mem{};
  const uint64_t min_int64 = uint64_t{1} << 63;
  std::memcpy(&mem[data / 4], &min_int64, sizeof(min_int64));
  upload(mem, entry,
         {info,
          0x0000b103,         // ld x2, 0(x1)
          addi(3, 0, 0xfff),  // li x3, -1
          0x02314233,         // div x4, x2, x3
          0x023162b3,         // rem x5, x2, x3
          0x0040b423,         // sd x4, 8(x1)
          0x0050b823,         // sd x5, 16(x1)
          addi(6, 0, 1),
          0x0261d23b,  // divuw x4, x3, x6
          0x0040bc23,  // sd x4, 24(x1)
          ecall});
  run(create(mem));
  std::array<uint64_t, 3> result{};
  std::memcpy(result.data(), &mem[(data + 8) / 4], sizeof(result));
  expect("signed division overflow", result[0], min_int64);
  expect("signed remainder overflow", result[1], 0);
  expect("sign-extended DIVUW", result[2], UINT64_MAX);
}

struct Denied {
  SimtsimAotAccess mode;
  uint64_t address;
};
int allow_except(void *user, uint64_t addr, uint32_t, SimtsimAotAccess access) {
  auto *denied = static_cast<const Denied *>(user);
  return access != denied->mode || addr != denied->address;
}

void test_traps() {
  struct Case {
    uint32_t pc, op, address;
    Denied denied;
    uint64_t cause, epc, tval;
  };
  constexpr Denied none{SIMTSIM_AOT_FETCH, UINT64_MAX};
  const Case cases[] = {
      {entry, 0xffffffff, data, none, 2, entry + 4, 0xffffffff},
      {entry + 2, ecall, data, none, 0, entry + 2, entry + 2},
      // jalr x0, 2(x1) faults at the jump instruction, not its target.
      {entry, 0x00208067, data, none, 0, entry + 4, data + 2},
      {entry, ecall, data, {SIMTSIM_AOT_FETCH, entry}, 1, entry, entry},
      {entry, lw, data + 1, none, 4, entry + 4, data + 1},
      {entry, sw(2, 1), data + 1, none, 6, entry + 4, data + 1},
      {entry, lw, data, {SIMTSIM_AOT_LOAD, data}, 5, entry + 4, data},
      {entry, sw(2, 1), data, {SIMTSIM_AOT_STORE, data}, 7, entry + 4, data},
      {entry, amoadd, data, {SIMTSIM_AOT_ATOMIC, data}, 7, entry + 4, data},
      {entry, lw, sizeof(Image), none, 5, entry + 4, sizeof(Image)},
  };
  for (auto test : cases) {
    alignas(8) Image mem{};
    upload(mem, entry, {info, test.op, sw(0, 1, 8), ecall});
    mem[data / 4 + 2] = 0xfeed;
    auto dispatch = create(mem, allow_except, &test.denied);
    SimtsimAotTrap trap{};
    const int status = simtsim_aot_run_workgroup(dispatch.get(), test.pc,
                                                 test.address, 1, 0, 0, &trap);
    expect("guest trap status", status, 1);
    expect("mcause", trap.mcause, test.cause);
    expect("mepc", trap.mepc, test.epc);
    expect("mtval", trap.mtval, test.tval);
    expect("following store suppressed", mem[data / 4 + 2], 0xfeed);
  }
}
}  // namespace

int main() {
  test_code_lifetime();
  test_work_items();
  test_atomic_barrier_clock();
  test_stack_remap();
  test_division_edges();
  test_traps();
}
