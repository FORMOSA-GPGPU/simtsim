#include "real_cuda.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "llvm/ADT/StringExtras.h"
#include "real_ptx.h"
#include "riscv_aot_cuda.h"
#include "wginfo.h"

namespace cuda {
namespace {

struct Context {
  explicit Context(CUcontext ctx) { check(cuCtxPushCurrent(ctx)); }
  ~Context() {
    CUcontext ctx;
    cuCtxPopCurrent(&ctx);
  }
};

}  // namespace

uint8_t *RealDevice::init(uint64_t size, const SimtsimRealResources &r,
                          std::span<const SimtsimRealRegion> regions) {
  check(cuInit(0));
  check(cuDeviceGet(&device, 0));
  int concurrent;
  check(cuDeviceGetAttribute(
      &concurrent, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, device));
  if (!concurrent)
    throw std::runtime_error("CUDA requires concurrent managed access");
  check(cuDevicePrimaryCtxRetain(&context, device));
  Context current(context);
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

  capacity = std::min<uint64_t>(std::extent_v<decltype(RealState::groups)>,
                                r.wginfo_size / sizeof(WGInfo));
  uint64_t stride =
      uint64_t{16 * SIMTSIM_WARP_SIZE} * r.stack_bytes_per_thread +
      r.local_mem_size;
  uint64_t header = sizeof(RealState) + regions.size_bytes();
  if ((stride & 7) || stride > (UINT64_MAX - header - size) / capacity)
    throw std::runtime_error("invalid private memory size");
  CUdeviceptr allocation;
  check(cuMemAllocManaged(&allocation, header + capacity * stride + size,
                          CU_MEM_ATTACH_GLOBAL));
  state = reinterpret_cast<RealState *>(allocation);
  state->resources = r;
  state->region_count = regions.size();
  std::memcpy(state + 1, regions.data(), regions.size_bytes());
  state->scratch = reinterpret_cast<uint8_t *>(state) + header;
  state->backing = state->scratch + capacity * stride;

  // Host writes must remain visible even while a guest is spinning.
  void *flag;
  check(cuMemHostAlloc(&flag, sizeof(uint32_t), CU_MEMHOSTALLOC_DEVICEMAP));
  cancel = static_cast<uint32_t *>(flag);
  *cancel = 0;
  CUdeviceptr mapped;
  check(cuMemHostGetDevicePointer(&mapped, flag, 0));
  state->stop = mapped;
  return state->backing;
}

RealDevice::~RealDevice() {
  if (!context) return;
  if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
    if (stream) cuStreamDestroy(stream);
    kernel_cache_.clear();
    if (state) cuMemFree(reinterpret_cast<CUdeviceptr>(state));
    if (cancel) cuMemFreeHost(cancel);
    CUcontext old;
    cuCtxPopCurrent(&old);
  }
  cuDevicePrimaryCtxRelease(device);
}

void RealDevice::stop() { std::atomic_ref(*cancel).store(1); }

SimtsimRunResult RealDevice::launch(const SimtsimRealMemory &memory,
                                    const SimtsimKernelLaunch &p, WGInfo info,
                                    SimtsimTrap *first_trap) {
  Context current(context);
  static const std::string driver(reinterpret_cast<char *>(real_ptx),
                                  real_ptx_len);
  auto guest = AOTCUDABuilder().translate_loaded(memory, p);
  // LLVM numbers callseq comments across translations of the same guest.
  std::string key;
  key.reserve(guest.size());
  for (auto line : llvm::split(guest, '\n')) {
    key += line.split("// callseq ").first;
    key += '\n';
  }
  auto &kernel =
      kernel_cache_.try_emplace(std::move(key), guest, driver).first->second;
  CUfunction fn = kernel.get_kernel();
  constexpr unsigned warp = SIMTSIM_WARP_SIZE;
  const unsigned threads = (info.num_threads + warp - 1) / warp * warp;
  state->remap = p.remap_stack;
  unsigned count = 0;
  bool trapped = false;
  uint64_t entry = p.entry_pc, slot = state->resources.wginfo_addr;
  void *args[] = {&entry, &slot, &info.kargs, &info.trampoline, &state};
  auto flush = [&] {
    if (std::atomic_ref(*cancel).load()) return -1;
    check(cuLaunchKernel(fn, count, 1, 1, threads, 1, 1, 0, stream, args,
                         nullptr));
    check(cuStreamSynchronize(stream));
    for (unsigned i = 0; i < count && !trapped; ++i) {
      const Group &g = state->groups[i];
      if (g.trapped) {
        if (first_trap) *first_trap = g.trap;
        trapped = true;
      }
    }
    count = 0;
    return std::atomic_ref(*cancel).load() ? -1 : 0;
  };

  // Stage slots in enumeration order so trap reporting is independent of
  // CUDA block scheduling.
  WGInfo record;
  int rc = execute_loaded_kernel(
      entry, 0, reinterpret_cast<uint8_t *>(&record), sizeof(record), info, 0,
      GroupOrder::ZFirst, [&](auto, auto, auto) {
        auto addr = slot + count * sizeof(record);
        if (!memory.validate(memory.user, addr, sizeof(record),
                             SIMTSIM_REAL_STORE))
          return -1;
        std::memcpy(memory.backing + addr, &record, sizeof(record));
        state->groups[count++].trapped = 0;
        return count == capacity ? flush() : 0;
      });
  if (rc < 0 || (count && flush() < 0)) return SIMTSIM_RUN_ENGINE_ERROR;
  return trapped ? SIMTSIM_RUN_GUEST_TRAP : SIMTSIM_RUN_OK;
}

}  // namespace cuda
