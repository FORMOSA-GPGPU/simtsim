#pragma once

#include <cuda.h>

#include <string>
#include <unordered_map>

namespace cuda {
void check(CUresult r);
}

class NVPTXCompiler {
 public:
  /* gfx selects the aot_gfx.cu driver over aot_sim.cu; a non-null shared_ctx is
     reused instead of creating a context, letting graphics shaders share one.
   */
  NVPTXCompiler(const std::string &aot_ptx, int maxreg, bool gfx = false,
                CUcontext shared_ctx = nullptr);
  // Precompiled driver PTX, using the caller's current CUDA context.
  NVPTXCompiler(const std::string &aot_ptx, const std::string &driver_ptx);
  NVPTXCompiler(const NVPTXCompiler &) = delete;
  NVPTXCompiler &operator=(const NVPTXCompiler &) = delete;
  ~NVPTXCompiler();
  using Cache = std::unordered_map<std::string, NVPTXCompiler>;
  CUfunction &get_kernel() { return kernel_; }
  CUfunction get_function(const char *name);
#ifdef SIMTSIM_TRACE
  /* Point the module's g_trace_stats at the per-launch counter buffer */
  void set_trace_stats(CUdeviceptr stats, uint32_t num_slots);
#endif

 private:
  void link(CUlinkState state, const std::string &driver,
            const std::string &guest, bool gfx);
#ifdef SIMTSIM_TRACE
  CUdeviceptr trace_stats_sym_ = 0;
  CUdeviceptr trace_slots_sym_ = 0;
#endif
  CUcontext context_{};
  bool owns_context_ = false;
  CUmodule module_;
  CUfunction kernel_ = nullptr;
  std::unordered_map<std::string, CUfunction> fn_cache_;
};
