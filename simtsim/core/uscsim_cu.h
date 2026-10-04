#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda/thread_context.h"
#include "if_mem.h"
#include "simt.h"
#include "types.h"

class CUDATimer {
 public:
  explicit CUDATimer(bool bench = false);
  ~CUDATimer();

 private:
  cudaEvent_t start, stop;
  bool bench_;
};

class NVPTXCompiler {
 public:
  /* gfx selects the aot_gfx.cu driver over aot_sim.cu; a non-null shared_ctx is
     reused instead of creating a context, letting graphics shaders share one.
   */
  NVPTXCompiler(const std::string &aot_ptx, int maxreg, bool gfx = false,
                CUcontext shared_ctx = nullptr);
  ~NVPTXCompiler();
  CUfunction &get_kernel();
  CUfunction get_function(const char *name);
#ifdef SIMTSIM_TRACE
  /* Point the module's g_trace_stats at the per-launch counter buffer */
  void set_trace_stats(CUdeviceptr stats, uint32_t num_slots);
#endif

 private:
#ifdef SIMTSIM_TRACE
  CUdeviceptr trace_stats_sym_ = 0;
  CUdeviceptr trace_slots_sym_ = 0;
#endif
  CUcontext context_;
  bool owns_context_;
  CUmodule module_;
  CUfunction kernel_ = nullptr;
  std::unordered_map<std::string, CUfunction> fn_cache_;
};

class USCSimCU : public USCSimBase {
 public:
  USCSimCU(IF_MEM *mem, uint64_t mem_size, bool bench = false, int maxreg = 0);
  ~USCSimCU();
  void launch_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                        uint64_t num_threads,
                        TraceStats *stats = nullptr) override;
  void launch_kernel(uint64_t kernel_pc, uint64_t info_ptr, uint64_t stack_base,
                     uint64_t stack_size, Dim3 gridDim, Dim3 blockDim,
                     uint64_t arg_ptr, uint64_t trampoline,
                     uint64_t local_mem_base, uint64_t local_mem_size,
                     bool aot = false);
  /* internal_fb_base is the ROP target (0 for vertex shaders). */
  void launch_gfx_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                            uint64_t num_threads,
                            uint64_t internal_fb_base = 0);

  /* Batched vertex launch: every workgroup in one grid (num_workgroups blocks
     of wg_size threads). info_base points at a contiguous GfxVSInfo array (one
     per workgroup); each block reads its own record by blockIdx and
     self-assigns its stack from it. Tail threads past indices_count return
     early. */
  void launch_gfx_vs_batch(uint64_t vs_entry, uint64_t info_base,
                           uint32_t num_workgroups, uint32_t wg_size,
                           uint64_t indices_count);

  /* The quad_info array sits just above the simulated image, in the same device
     allocation (cuda_full mode). */
  uint64_t gfx_quad_info_base() const { return mem_size_; }
  uint32_t gfx_quad_info_capacity() const;
  /* The per-quad fragment-shader stack arena sits just above the quad_info
     array, also in the d_mem_ allocation, so a per-quad stack base is an
     ordinary simulated address. */
  uint64_t gfx_stack_arena_base() const { return gfx_stack_arena_base_; }
  /* Unified packed depth|color framebuffer for the one-launch opaque path; sits
     just above the stack arena in the same d_mem_ allocation, so its base is an
     ordinary simulated address. */
  uint64_t gfx_packed_fb_base() const { return gfx_packed_fb_base_; }
  /* Pack the canonical color/zs buffers into the packed buffer (and back). */
  void launch_gfx_pack(uint64_t packed_base, uint64_t color_base,
                       uint64_t zs_base);
  void launch_gfx_resolve(uint64_t packed_base, uint64_t color_base,
                          uint64_t zs_base);
  void launch_gfx_binning(uint64_t prim_count, uint32_t draw_type,
                          uint64_t index_base, uint64_t pos_base,
                          uint64_t viss_base, uint32_t cull_face,
                          uint32_t front_ccw);
  /* Block-per-primitive binning variant (selectable via the binblk config). */
  void launch_gfx_binning_block(uint64_t prim_count, uint32_t draw_type,
                                uint64_t index_base, uint64_t pos_base,
                                uint64_t viss_base, uint32_t cull_face,
                                uint32_t front_ccw);
  /* Rasterize one primitive into the quad_info array; returns the quad count.
   */
  uint32_t launch_gfx_rasterize_prim(uint64_t prim_id, uint32_t draw_type,
                                     uint64_t index_base, uint64_t pos_base,
                                     uint64_t viss_base,
                                     uint64_t gfxstate_addr);
  /* One batched pass (count + prefix-sum + fill) that fills
     base[prim]/count[prim] so the fragment stage replays each primitive's
     contiguous slice in order. */
  void launch_gfx_rasterize_all(uint64_t prim_count, uint32_t draw_type,
                                uint64_t index_base, uint64_t pos_base,
                                uint64_t viss_base, uint64_t gfxstate_addr,
                                std::vector<uint32_t> &base,
                                std::vector<uint32_t> &count);
  /* The ROP targets the packed framebuffer; with atomic the caller issues a
     single launch over every quad (atomicMin), else per-primitive serialized
     launches do a depth-test/blend RMW. */
  void launch_gfx_fs_batch(uint64_t fs_entry, uint64_t info_base,
                           uint32_t num_quads, uint64_t packed_base,
                           bool atomic);

  /* AOT counterparts of the launches above; shader_ptx is linked and cached per
     distinct shader. The workgroup launch serves the VS and the cuda_vsfs FS,
     the batch launch the packed cuda_full FS. */
  void launch_gfx_workgroup_aot(const std::string &shader_ptx,
                                uint64_t kernel_pc, uint64_t info_ptr,
                                uint64_t num_threads,
                                uint64_t internal_fb_base = 0);
  void launch_gfx_vs_batch_aot(const std::string &shader_ptx, uint64_t vs_entry,
                               uint64_t info_base, uint32_t num_workgroups,
                               uint32_t wg_size, uint64_t indices_count);
  void launch_gfx_fs_batch_aot(const std::string &shader_ptx, uint64_t fs_entry,
                               uint64_t info_base, uint32_t num_quads,
                               uint64_t packed_base, bool atomic);

  /* Translate a shader's PTX ahead of time so the per-draw vs_time/fs_time
     measure only kernel launches, not the one-time NVRTC+ptxas compile. */
  void compile_gfx_shader(const std::string &shader_ptx);

  /* Block until queued device work completes (batch launches are async). */
  void device_synchronize();

  /* Per-stage GPU kernel timing. reset before a stage, read after; only the
     real kernel launches are bracketed (transfers excluded). Active under
     bench_; nanoseconds, matching the compute-path CUDATimer. */
  void reset_gfx_kernel_timer();
  uint64_t gfx_kernel_ns() const;

  void load_mem(const uint8_t *host_ptr, size_t size, uint64_t device_addr);
  void unload_mem(uint8_t *host_ptr, size_t size, uint64_t device_addr);
  void set_aot_ptx(const std::string &code);
  void set_stack_remapper(const StackRemapper &r);

 private:
  void ensure_gfx_batch_buffers();
  void ensure_gfx_prim_buffers(uint64_t prim_count);
  void ensure_gfx_aot_context();
  NVPTXCompiler &get_gfx_kernel(const std::string &shader_ptx);

  uint8_t *h_mem_;
  uint64_t mem_size_;
  int *d_mem_;
  /* Simulated address of the FS stack arena (above the quad_info array in
     d_mem_). */
  uint64_t gfx_stack_arena_base_ = 0;
  /* Simulated address of the packed depth|color framebuffer (above the stack
     arena in d_mem_). */
  uint64_t gfx_packed_fb_base_ = 0;
  /* Lazily allocated batched-fragment resources (cuda_full mode) */
  uint32_t *d_gfx_count_ = nullptr;
  /* Per-primitive count / base / fill-cursor arrays for batched rasterization,
     grown to hold d_gfx_prim_cap_ primitives. */
  uint32_t *d_gfx_counts_ = nullptr;
  uint32_t *d_gfx_base_ = nullptr;
  uint32_t *d_gfx_cursor_ = nullptr;
  uint64_t d_gfx_prim_cap_ = 0;
#ifdef SIMTSIM_TRACE
  /* Counter buffer shared by every traced compute launch, one private column
     of TRACE_F_COUNT counters per guest warp. Grown on demand. */
  CUdeviceptr d_trace_stats_ = 0;
  size_t trace_slot_cap_ = 0;
  std::vector<uint64_t> h_trace_stats_;
  void ensure_trace_stats(size_t num_slots);
  void collect_trace_stats(size_t num_slots);
#endif
  std::string aot_ptx_;
  std::unordered_map<std::string, std::unique_ptr<NVPTXCompiler>> kernel_cache_;
  /* Graphics-shader AOT modules, keyed by shader PTX, sharing one CUDA context
     with the fixed-function kernels. */
  std::unordered_map<std::string, std::unique_ptr<NVPTXCompiler>>
      gfx_kernel_cache_;
  CUcontext gfx_aot_context_ = nullptr;
  /* Accumulated GPU kernel time for the current stage (nanoseconds). */
  uint64_t gfx_kernel_ns_ = 0;
  bool bench_;
  int maxreg_;
  cuda::StackRemapper stack_remapper_;

  void cuda_sim_aot(Dim3 grid_dim, Dim3 block_dim, uint64_t pc,
                    uint64_t info_ptr, uint64_t stack_base, uint64_t stack_size,
                    uint64_t arg_ptr, uint64_t trampoline,
                    uint64_t local_mem_base, uint64_t local_mem_size,
                    uint8_t *mem_base);
};
