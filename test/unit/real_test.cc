#include <simtsim/real.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t entry = 0x100;
constexpr uint32_t data = 0x600;
constexpr uint32_t ecall = 0x73;
constexpr uint32_t barrier = 0x102b;  // fsa.bar 0, 0

// Word-aligned backing shared directly by the caller and the execution engine.
using Image = std::array<uint32_t, 3 * 1024>;
void expect(const char *what, uint64_t got, uint64_t wanted) {
  if (got == wanted) return;
  std::fprintf(stderr, "%s: got 0x%llx, expected 0x%llx\n", what,
               static_cast<unsigned long long>(got),
               static_cast<unsigned long long>(wanted));
  std::exit(EXIT_FAILURE);
}

constexpr unsigned slot = 0x40;
constexpr unsigned status_addr = 0x20;
struct Kernel {
  explicit Kernel(Image &image, uint16_t threads = 1, uint64_t args = data)
      : memory{reinterpret_cast<uint8_t *>(image.data()), sizeof(image),
               nullptr, nullptr} {
    put16(0, 1);  // kernel dispatch header
    put16(2, 1);  // one dimension
    put16(4, threads);
    for (unsigned off : {6, 8, 12, 14, 16}) put16(off, 1);
    put64(32, args);
    put64(48, status_addr);
  }
  void put16(unsigned off, uint16_t value) {
    std::memcpy(packet + off, &value, sizeof(value));
  }
  void put64(unsigned off, uint64_t value) {
    std::memcpy(packet + off, &value, sizeof(value));
  }
  uint16_t launch(uint64_t pc = entry, uint64_t *clock = nullptr) {
    put64(24, pc);
    return simtsim_real_dispatch_packet(&memory, &resources, packet, clock,
                                        &stats);
  }
  struct Trap {
    uint64_t mcause, mepc, mtval;
  };
  Trap trap() const {
    Trap value;
    std::memcpy(&value, memory.backing + status_addr, sizeof(value));
    return value;
  }
  SimtsimRealMemory memory;
  SimtsimRealResources resources{slot, 128, 0, 0, 0, 0};
  SimtsimRealStats stats{};
  uint8_t packet[64]{};
};

void run(Image &image, unsigned threads = 1) {
  expect("kernel status", Kernel(image, threads).launch(),
         SIMTSIM_REAL_SUCCESS);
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
constexpr uint32_t kargs = 0x0400b083;          // ld x1, WGInfo.kargs(x1)
constexpr uint32_t lw = 0x0000a103;             // lw x2, 0(x1)
constexpr uint32_t amoadd = 0x0020a1af;         // amoadd.w x3, x2, (x1)

void test_code_lifetime() {
  alignas(8) Image mem{};
  upload(mem, entry, {info, kargs, lw, 0x00010067});  // jalr zero, 0(x2)
  constexpr uint32_t target = 0x300;
  mem[data / 4] = target;
  upload(mem, target, {addi(2, 0, 37), sw(2, 1, 4), ecall});
  Kernel kernel(mem);
  auto launch = [&](unsigned groups) {
    kernel.put16(12, groups);
    expect("kernel status", kernel.launch(), SIMTSIM_REAL_SUCCESS);
    return kernel.stats;
  };
  const auto first = launch(1);
  expect("indirect target result", mem[data / 4 + 1], 37);
  expect("translated indirect target", first.translated_blocks >= 2, true);
  const auto second = launch(2);
  expect("cache reused across work-groups", second.translated_blocks,
         first.translated_blocks);
  expect("native execution in both groups", second.native_block_calls,
         2 * first.native_block_calls);
  mem[target / 4] = addi(2, 0, 95);
  launch(1);
  expect("reloaded indirect target result", mem[data / 4 + 1], 95);
}

void test_grid_trap_order() {
  alignas(8) Image mem{};
  upload(mem, entry,
         {info,
          0x0400b103,              // ld x2, WGInfo.kargs(x1)
          0x0040a183, 0x00c0a203,  // lw x3, wg_id.x; lw x4, wg_id.z
          0x00119193, 0x004181b3,  // x3 = 2*x + z
          0x00012283, addi(6, 5, 1), sw(6, 2),  // increment group count
          0x00229293, 0x002282b3, sw(3, 5, 4),  // append id to the arrival log
          0x00219193, addi(3, 3, 1), 0x0001a383, ecall});  // lw from 4*id + 1
  Kernel kernel(mem);
  kernel.put16(2, 3);
  kernel.put16(12, 2);
  kernel.put16(16, 2);
  expect("kernel trap", kernel.launch(), SIMTSIM_REAL_EXCEPTION);
  expect("first group fault", kernel.trap().mtval, 1);
  expect("all groups ran despite faults", mem[data / 4], 4);
  for (unsigned i = 0; i < 4; ++i)
    expect("z advances first", mem[data / 4 + 1 + i], i);
  kernel.memory.size = slot + 127;
  expect("WGInfo slot exceeds backing", kernel.launch(),
         SIMTSIM_REAL_UNKNOWN_ERROR);
}

void test_work_items() {
  alignas(8) Image mem{};
  constexpr unsigned threads = 6;
  constexpr unsigned stride = 64;
  constexpr unsigned rows = data + 128;
  constexpr std::array<unsigned, 13> ids{0xbd0, 0xbd1, 0xbd2, 0xbc0, 0xbf0,
                                         0xbf1, 0xbf2, 0xbf4, 0xbf5, 0xbf6,
                                         0xbf8, 0xbf9, 0xbfa};
  std::vector<uint32_t> words{
      info,
      0x0340a403,
      kargs,
      csr(0xf14, 2, 5, 0),
      csr(0xfd0, 2, 6, 0),
      0x00629393,  // slli x7, x5, 6       (thread's result row)
      0x007083b3,
      addi(7, 7, rows - data),
      csr(0xfc2, 2, 9, 0),
      sw(9, 7, 56),  // record entry mask for every hart
      0x0082e463,    // bltu x5, x8, .+8
      ecall,         // padding lanes exit in guest code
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
  for (unsigned tid = threads; tid < 8; ++tid)
    mem[(rows + tid * stride) / 4] = 0xfeed;
  run(mem, threads);
  for (unsigned tid = 0; tid < 8; ++tid) {
    const auto row = (rows + tid * stride) / 4;
    expect("all physical lanes start at entry", mem[row + 56 / 4], 0xf);
    if (tid >= threads) {
      expect("padding hart exited before the payload", mem[row], 0xfeed);
      continue;
    }
    for (unsigned i = 0; i < ids.size(); ++i) {
      const unsigned writer = i < 3 ? tid : tid - tid % 4;
      expect("work-item CSR", mem[row + i], writer + i + 1);
    }
    expect("hardware lanes in partial warp", mem[row + ids.size()], 4);
  }
  expect("no third warp launched", mem[(rows + 8 * stride + 56) / 4], 0);
}

void test_atomic_barrier_clock() {
  alignas(8) Image mem{};
  upload(mem, entry,
         {info, kargs, csr(0xc00, 2, 5, 0), addi(2, 0, 1), amoadd, barrier,
          0x0330000f,  // fence rw, rw
          lw, csr(0xf14, 2, 7, 0),
          0x00339393,  // slli x7, x7, 3
          0x007083b3,  // add x7, x1, x7
          sw(2, 7, 4), csr(0xc00, 2, 6, 0),
          0x0062b333,  // sltu x6, x5, x6
          sw(6, 7, 8), csr(0xb02, 2, 6, 0), sw(6, 7, 128), ecall});
  run(mem, 8);
  expect("atomic increments", mem[data / 4], 8);
  const auto retired = mem[(data + 128) / 4];
  expect("warp retired instructions", retired > 0, true);
  for (unsigned tid = 0; tid < 8; ++tid) {
    expect("barrier visibility", mem[data / 4 + 1 + 2 * tid], 8);
    expect("advancing guest cycle", mem[data / 4 + 2 + 2 * tid], 1);
    expect("per-warp minstret", mem[(data + 128 + 8 * tid) / 4], retired);
  }
}

void test_atomic_edges() {
  for (const bool word : {true, false}) {
    const uint64_t sign = uint64_t{1} << (word ? 31 : 63);
    const uint64_t positive = sign - 1;
    const uint64_t neighbor = word ? 0xdeadbeef00000000 : 0;
    const uint64_t upper_operand = word ? 0x1234567800000000 : 0;
    // Exercise both sides of the sign boundary, each as destination and source.
    struct Case {
      const char *name;
      unsigned funct5;
      uint64_t expected;
    };
    const Case cases[] = {{"amomin", 0x10, sign},
                          {"amomax", 0x14, positive},
                          {"amominu", 0x18, positive},
                          {"amomaxu", 0x1c, sign}};
    auto check = [&](const char *name, unsigned funct5, uint64_t initial,
                     uint64_t operand, uint64_t compare, uint64_t expected) {
      alignas(8) Image mem{};
      const uint32_t amo = (funct5 << 27) | (word ? 0x0020a1af : 0x0020b1af);
      upload(
          mem, entry,
          {csr(0xf14, 2, 4, 0), 0x00020463, ecall,  // only hart 0 runs the AMO
           info, kargs,
           0x0080b103,        // ld x2, 8(x1) (operand)
           0x0100b183,        // ld x3, 16(x1) (expected for CAS)
           amo | 0x06000000,  // amo.aqrl x3, x2, (x1)
           0x0030bc23,        // sd x3, 24(x1) (returned old value)
           ecall});
      std::array<uint64_t, 4> row{neighbor | initial, upper_operand | operand,
                                  compare, 0};
      std::memcpy(&mem[data / 4], row.data(), sizeof(row));
      run(mem);
      std::memcpy(row.data(), &mem[data / 4], sizeof(row));
      char label[48];
      std::snprintf(label, sizeof(label), "%s.%c stored value", name,
                    word ? 'w' : 'd');
      expect(label, row[0], neighbor | expected);
      std::snprintf(label, sizeof(label), "%s.%c returned value", name,
                    word ? 'w' : 'd');
      const bool extend = word && (initial & sign);
      expect(label, row[3], extend ? initial | 0xffffffff00000000 : initial);
    };
    for (const auto &test : cases) {
      check(test.name, test.funct5, sign, positive, 0, test.expected);
      check(test.name, test.funct5, positive, sign, 0, test.expected);
    }
    // CAS.W ignores the upper compare bits; CAS.D must compare all 64 bits.
    check("amocas match", 5, sign, positive, upper_operand | sign, positive);
    const uint64_t mismatch = word ? (sign ^ 1) : (sign ^ (uint64_t{1} << 32));
    check("amocas mismatch", 5, sign, positive, mismatch, sign);
  }
}

void test_stack_remap() {
  constexpr uint32_t stack = 0x1000;
  constexpr uint32_t slots = 64;
  constexpr uint32_t per_thread = 64;
  constexpr uint32_t end = stack + slots * per_thread;
  constexpr uint32_t single_entry = entry - 12;
  alignas(8) Image mem{};
  upload(mem, single_entry, {csr(0xf14, 2, 4, 0), 0x00020463, ecall});
  upload(mem, entry,
         {info, kargs, csr(0xf14, 2, 2, 0),
          0x00611193,  // slli x3, x2, 6 (64-byte private stack per lane)
          0x003080b3,  // add x1, x1, x3
          addi(2, 2, 1), sw(2, 1, 8), ecall});
  auto launch = [&](uint32_t pointer, uint32_t threads, uint32_t stack_bytes) {
    Kernel kernel(mem, threads, pointer);
    kernel.resources.stack_base = stack;
    kernel.resources.stack_bytes_per_thread = per_thread;
    if (stack_bytes) kernel.put16(2, 1 | 8);
    expect("stack write", kernel.launch(threads == 1 ? single_entry : entry),
           SIMTSIM_REAL_SUCCESS);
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

void test_barrier_deadlock() {
  alignas(8) Image mem{};
  // csrr x5,xwid; beqz x5,exit; fsa.bar 0,0; exit: ecall
  upload(mem, entry, {csr(0xfc0, 2, 5, 0), 0x00028463, barrier, ecall});
  for (unsigned threads : {6, 8, 12})
    expect("exited warp at work-group barrier", Kernel(mem, threads).launch(),
           SIMTSIM_REAL_UNKNOWN_ERROR);
  // A single partial warp exits without any peers waiting for it.
  run(mem, 3);
}

void test_device_clock() {
  alignas(8) Image mem{};
  uint64_t device_cycle = 1000;
  uint64_t second_device_cycle = 0;
  auto launch = [&](uint64_t *clock) {
    Kernel kernel(mem);
    expect("clock dispatch", kernel.launch(entry, clock), SIMTSIM_REAL_SUCCESS);
    expect("new dispatch compiled its own native block",
           kernel.stats.translated_blocks, 1);
    uint64_t observed;
    std::memcpy(&observed, &mem[data / 4], sizeof(observed));
    return observed;
  };
  upload(mem, entry, {info, kargs, csr(0xc00, 2, 5, 0), 0x0050b023, ecall});
  const auto first = launch(&device_cycle);
  expect("initial cycle comes from device", first > 1000, true);
  const auto saved = device_cycle;
  const auto other = launch(&second_device_cycle);
  expect("cold second device clock", other < first, true);
  expect("device clocks isolated", device_cycle, saved);
  expect("next dispatch clock advances", launch(&device_cycle) > saved, true);
  expect("standalone private clock starts cold", launch(nullptr), other);
}

void test_rounding_and_flags() {
  alignas(8) Image mem{};
  // Each lane has a 64-byte row: frm, 1.0f, addend and divisor, then results.
  upload(mem, entry,
         {info,
          kargs,
          csr(0xf14, 2, 2, 0),
          0x00611113,
          0x002080b3,  // x1 += tid * 64
          csr(3, 2, 6, 0),
          sw(6, 1, 16),
          lw,
          csr(2, 1, 0, 2),
          0x0040a183,
          0x0080a203,
          0x00c0a283,  // lw x3, x4, x5 from row
          0x0041f353,
          sw(6, 1, 20),  // fadd.s x6, x3, x4, dyn
          0x00418353,
          sw(6, 1, 24),  // fadd.s x6, x3, x4, rne
          csr(1, 2, 6, 0),
          sw(6, 1, 28),
          0x1851f053,  // fdiv.s x0, x3, x5, dyn
          csr(1, 5, 6, 0),
          sw(6, 1, 32),  // read and clear accrued flags
          csr(3, 2, 6, 0),
          sw(6, 1, 36),
          0x1851f053,
          ecall});  // leave DZ set on lane 0
  for (unsigned lane = 0; lane < 4; ++lane) {
    auto *row = &mem[(data + lane * 64) / 4];
    row[0] = lane ? 0 : 3;           // RNE, RUP
    row[1] = 0x3f800000;             // 1.0f
    row[2] = lane ? 0 : 0x33800000;  // 0.0f, half an ulp at 1.0f
    row[3] = lane ? 0x3f800000 : 0;  // 1.0f, 0.0f
  }
  for (int dispatch = 0; dispatch < 2; ++dispatch) {
    run(mem, 4);
    for (unsigned lane = 0; lane < 4; ++lane) {
      const auto *row = &mem[(data + lane * 64) / 4];
      expect("initial fcsr", row[4], 0);
      expect("lane rounding mode", row[5], lane ? 0x3f800000 : 0x3f800001);
      expect("explicit RNE", row[6], 0x3f800000);
      expect("lane NX", row[7], lane ? 0 : 1);
      expect("accrued NX and DZ", row[8], lane ? 0 : 9);
      expect("cleared flags preserve frm", row[9], row[0] << 5);
    }
  }
}

void test_division_edges() {
  for (bool word : {false, true}) {
    alignas(8) Image mem{};
    const uint32_t w = word ? 0x8 : 0;  // OP-32 versus OP
    upload(mem, entry,
           {info, kargs, 0x0000b103, 0x0080b183,  // ld x2, 0(x1); ld x3, 8(x1)
            0x02314233 | w, 0x0040b823,  // div[w] x4, x2, x3; sd x4, 16(x1)
            0x02315233 | w, 0x0040bc23,  // divu[w]; sd x4, 24(x1)
            0x02316233 | w, 0x0240b023,  // rem[w]; sd x4, 32(x1)
            0x02317233 | w, 0x0240b423,  // remu[w]; sd x4, 40(x1)
            ecall});
    const uint64_t max = word ? UINT32_MAX : UINT64_MAX;
    const uint64_t min = uint64_t{1} << (word ? 31 : 63);
    const uint64_t sign_extended_min = word ? 0xffffffff80000000ULL : min;
    // W arithmetic ignores the upper 32 bits of inputs and sign-extends
    // every output, including unsigned results and remainders by zero.
    struct Case {
      uint64_t lhs, rhs;
      std::array<uint64_t, 4> expected;
    };
    const Case cases[] = {
        {min,
         word ? uint64_t{1} << 32 : 0,
         {UINT64_MAX, UINT64_MAX, sign_extended_min, sign_extended_min}},
        {min, max, {sign_extended_min, 0, 0, sign_extended_min}},
        {max, 1, {UINT64_MAX, UINT64_MAX, 0, 0}},
        {max, 2, {0, max / 2, UINT64_MAX, 1}},
        {max, max, {1, 1, 0, 0}},
    };
    const char *names[] = {word ? "DIVW" : "DIV", word ? "DIVUW" : "DIVU",
                           word ? "REMW" : "REM", word ? "REMUW" : "REMU"};
    for (const auto &c : cases) {
      std::memcpy(&mem[data / 4], &c.lhs, sizeof(c.lhs));
      std::memcpy(&mem[(data + 8) / 4], &c.rhs, sizeof(c.rhs));
      run(mem);
      std::array<uint64_t, 4> result;
      std::memcpy(result.data(), &mem[(data + 16) / 4], sizeof(result));
      for (size_t i = 0; i < result.size(); ++i)
        expect(names[i], result[i], c.expected[i]);
    }
  }
}

struct Denied {
  SimtsimRealAccess mode;
  uint64_t address;
};
int allow_except(void *user, uint64_t addr, uint32_t,
                 SimtsimRealAccess access) {
  auto *denied = static_cast<const Denied *>(user);
  return access != denied->mode || addr != denied->address;
}

void test_packet_abi() {
  alignas(8) Image mem{};
  upload(mem, entry, {ecall});
  Kernel kernel(mem, 2);
  kernel.resources = {slot, 128, 0x1000, 64, 0x2000, 256};
  kernel.put16(2, 3 | 4);  // three dimensions, printf prefix
  kernel.put16(6, 3);
  kernel.put16(8, 4);
  kernel.put16(10, 193);
  kernel.put16(14, 2);
  for (int i = 0; i < 3; ++i) kernel.put16(18 + 2 * i, 0x100 + i);
  constexpr uint64_t trampoline = 0x12345678abcdef00;
  kernel.put64(40, trampoline);
  kernel.put64(56, UINT64_MAX);  // opaque token, never a guest pointer
  const uint64_t meta[] = {0x1122334455667788, 0x8877665544332211,
                           0xdeadbeef0000002a};
  std::memcpy(&mem[data / 4], meta, sizeof(meta));
  std::memset(&mem[status_addr / 4], 0xff, 24);
  expect("v3 success", kernel.launch(), 1);
  const uint32_t dimensions[] = {3, 0, 1, 0,     2,     3,     4,
                                 1, 2, 1, 0x100, 0x101, 0x102, 24};
  expect("WGInfo dimensions and final group",
         std::memcmp(&mem[slot / 4], dimensions, sizeof(dimensions)), 0);
  const uint64_t tail[] = {trampoline, data + 24, 0x1000,  64, 0x2000,
                           193,        meta[0],   meta[1], 42};
  expect("WGInfo trampoline, kargs and stack",
         std::memcmp(&mem[(slot + 56) / 4], tail, 28), 0);
  // Offset 84 is ABI padding after stack_size.
  expect("WGInfo local memory and printf",
         std::memcmp(&mem[(slot + 88) / 4], tail + 4, 40), 0);
  const uint64_t zero[3]{};
  expect("all status words cleared",
         std::memcmp(&mem[status_addr / 4], zero, sizeof(zero)), 0);

  for (const auto [offset, value] :
       {std::pair{2, 0}, {2, 17}, {4, 0}, {4, 65}, {10, 257}, {12, 0}}) {
    Kernel bad = kernel;
    bad.put16(offset, value);
    std::memset(&mem[status_addr / 4], 0xff, 24);
    expect("bad packet dimensions or flags", bad.launch(), 2);
    expect("rejected kernel clears status",
           std::memcmp(&mem[status_addr / 4], zero, 24), 0);
    expect("rejected kernel never executed", bad.stats.native_block_calls, 0);
  }
  // CP payload access has a different address map from guest load/store.
  Denied denied{SIMTSIM_REAL_PAYLOAD, data};
  kernel.memory.validate = allow_except;
  kernel.memory.user = &denied;
  expect("printf outside payload", kernel.launch(), 4);
  kernel.put16(2, 3);  // ordinary kernarg needs no CP payload access
  expect("no printf prefix", kernel.launch(), 1);
  denied.address = status_addr;
  mem[status_addr / 4] = 0xfeed;
  expect("status outside payload", kernel.launch(), 4);
  expect("invalid status not written", mem[status_addr / 4], 0xfeed);
  kernel.put64(48, UINT64_MAX - 8);
  expect("status crosses backing", kernel.launch(), 4);
  kernel.put64(48, 0);
  expect("guest trap without status storage", kernel.launch(entry + 2), 3);
  kernel.put16(0, 6);  // memory copy packet is owned by the caller
  expect("wrong packet header", kernel.launch(), 4);
}

void test_fp_comparisons() {
  for (bool single : {true, false}) {
    const uint64_t one = single ? 0x3f800000 : 0x3ff0000000000000;
    const uint64_t qnan = single ? 0x7fc00000 : 0x7ff8000000000000;
    const uint64_t snan = single ? 0x7f800001 : 0x7ff0000000000001;
    const uint64_t negzero = single ? 0xffffffff80000000 : 0x8000000000000000;
    auto fp = [&](unsigned funct7, unsigned funct3) {
      // x4 = op(x2, x3)
      return ((funct7 + !single) << 25) | (3u << 20) | (2u << 15) |
             (funct3 << 12) | (4u << 7) | 0x53;
    };
    struct Case {
      uint32_t op;
      uint64_t a, b, result, flags;
    };
    const Case cases[] = {
        {fp(0x50, 2), qnan, one, 0, 0},  // feq
        {fp(0x50, 2), one, snan, 0, 16},
        {fp(0x50, 2), 0, negzero, 1, 0},
        {fp(0x50, 1), qnan, one, 0, 16},   // flt
        {fp(0x50, 0), one, qnan, 0, 16},   // fle
        {fp(0x14, 0), qnan, one, one, 0},  // fmin
        {fp(0x14, 1), qnan, one, one, 0},  // fmax
        {fp(0x14, 1), one, snan, one, 16},
        {fp(0x14, 0), snan, qnan, qnan, 16},
        {fp(0x14, 0), 0, negzero, negzero, 0},
        {fp(0x14, 1), negzero, 0, 0, 0},
        {fp(0x10, 0), 0, negzero, negzero, 0},  // fsgnj
    };
    for (const auto &c : cases) {
      alignas(8) Image mem{};
      std::array<uint64_t, 4> values{c.a, c.b};
      std::memcpy(&mem[data / 4], values.data(), sizeof(values));
      upload(mem, entry,
             {info, kargs, 0x0000b103, 0x0080b183, c.op, 0x0040b823,
              csr(1, 2, 4, 0), 0x0040bc23, ecall});
      run(mem);
      std::memcpy(values.data(), &mem[data / 4], sizeof(values));
      expect("FP comparison or selection", values[2], c.result);
      expect("FP invalid flag", values[3], c.flags);
    }
  }
}

void test_traps() {
  struct Case {
    uint32_t pc, op, address;
    Denied denied;
    uint64_t cause, epc, tval;
  };
  constexpr Denied none{SIMTSIM_REAL_FETCH, UINT64_MAX};
  const Case cases[] = {
      {entry, 0xffffffff, data, none, 2, entry + 8, 0xffffffff},
      {entry + 2, ecall, data, none, 0, entry + 2, entry + 2},
      // jalr x0, 2(x1) faults at the jump instruction, not its target.
      {entry, 0x00208067, data, none, 0, entry + 8, data + 2},
      {entry, ecall, data, {SIMTSIM_REAL_FETCH, entry}, 1, entry, entry},
      {entry, lw, data + 1, none, 4, entry + 8, data + 1},
      {entry, sw(2, 1), data + 1, none, 6, entry + 8, data + 1},
      {entry, lw, data, {SIMTSIM_REAL_LOAD, data}, 5, entry + 8, data},
      {entry, sw(2, 1), data, {SIMTSIM_REAL_STORE, data}, 7, entry + 8, data},
      {entry, amoadd, data, {SIMTSIM_REAL_ATOMIC, data}, 7, entry + 8, data},
      {entry, lw, sizeof(Image), none, 5, entry + 8, sizeof(Image)},
  };
  for (auto test : cases) {
    alignas(8) Image mem{};
    upload(mem, entry, {info, kargs, test.op, sw(0, 1, 8), ecall});
    mem[data / 4 + 2] = 0xfeed;
    Kernel kernel(mem, 1, test.address);
    kernel.memory.validate = allow_except;
    kernel.memory.user = &test.denied;
    expect("guest trap status", kernel.launch(test.pc), SIMTSIM_REAL_EXCEPTION);
    const auto &trap = kernel.trap();
    expect("mcause", trap.mcause, test.cause);
    expect("mepc", trap.mepc, test.epc);
    expect("mtval", trap.mtval, test.tval);
    expect("following store suppressed", mem[data / 4 + 2], 0xfeed);
  }

  // A padding hart can fault if guest startup lets it reach a misaligned store.
  alignas(8) Image mem{};
  upload(mem, entry,
         {info, kargs, csr(0xf14, 2, 2, 0), 0x00010463, sw(0, 1, 1), ecall});
  Kernel kernel(mem);
  expect("padding hart store fault", kernel.launch(), SIMTSIM_REAL_EXCEPTION);
  const auto &trap = kernel.trap();
  expect("padding hart mcause", trap.mcause, 6);
  expect("padding hart mepc", trap.mepc, entry + 16);
  expect("padding hart mtval", trap.mtval, data + 1);
}
}  // namespace

int main() {
  test_code_lifetime();
  test_grid_trap_order();
  test_packet_abi();
  test_work_items();
  test_atomic_barrier_clock();
  test_atomic_edges();
  test_stack_remap();
  test_barrier_deadlock();
  test_device_clock();
  test_rounding_and_flags();
  test_division_edges();
  test_traps();
  test_fp_comparisons();
}
