#pragma once

#include "real.h"
#include "types.h"

#ifndef __CUDACC__
#include <cuda.h>

#include <span>

#include "nvptx_compiler.h"
#endif

namespace cuda {

struct Group {
  uint32_t trapped;
  SimtsimTrap trap;
};

// The driver and the generated dispatch share one managed allocation.
struct RealState {
  uint8_t *backing, *scratch;
  uint64_t stop;
  SimtsimRealResources resources;
  uint32_t region_count;
  bool remap;
  Group groups[128];
  // Followed by region_count SimtsimRealRegion descriptors.
};

#ifndef __CUDACC__
class RealDevice {
 public:
  uint8_t *init(uint64_t size, const SimtsimRealResources &resources,
                std::span<const SimtsimRealRegion> regions);
  ~RealDevice();
  void stop();
  SimtsimRunResult launch(const SimtsimRealMemory &memory,
                          const SimtsimKernelLaunch &launch, WGInfo info,
                          SimtsimTrap *first_trap);

 private:
  NVPTXCompiler::Cache kernel_cache_;
  CUdevice device{};
  CUcontext context{};
  CUstream stream{};
  uint32_t *cancel = nullptr;
  RealState *state = nullptr;
  unsigned capacity = 0;
};
#endif

}  // namespace cuda
