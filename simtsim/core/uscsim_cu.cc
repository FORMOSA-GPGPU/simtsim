#include "core/uscsim_cu.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include <array>
#include <cassert>
#include <chrono>
#include <string>
#include <vector>

#include "cuda/ccbind.h"
#include "embedded_aot_gfx.cu.h"
#include "embedded_aot_sim.cu.h"
#include "embedded_thread_context.h.h"
#include "embedded_types.h.h"
#include "fmt/color.h"
#include "fmt/core.h"
#include "gfx/types.h"
#include "if_mem.h"
#include "simt.h"
#include "types.h"

/* Capacity of the per-primitive quad_info array (and the per-block stack
   arena), bounded by the number of 2x2 quads in a 640x480 frame. */
static constexpr uint32_t kGfxQuadCapacity = (640 / 2) * (480 / 2);
/* Per-quad stack arena slice (4 lanes, 0x100 each) */
static constexpr uint64_t kGfxStackSpan = gfx::kGfxQuadStackBytes;
static_assert(kGfxStackSpan == 0x400, "fragment stack window is 0x400 bytes");
/* The batched rasterizer holds every primitive's quads at once, so the
   quad_info arena is sized for several frames of overdraw. */
static constexpr uint32_t kGfxOverdrawFactor = 8;
static constexpr uint32_t kTotalQuadCapacity =
    kGfxQuadCapacity * kGfxOverdrawFactor;
/* Packed fragment batch: 8 quads (32 lanes) per CUDA block, matching the
   interpreter (cuda/simt.cuh QUADS_PER_BLOCK / aot_gfx.cu). */
static constexpr uint32_t kQuadsPerBlock = 8;

#define CHECK_CUDA(call)                                       \
  {                                                            \
    cudaError_t err = call;                                    \
    if (err != cudaSuccess) {                                  \
      fmt::print("CUDA Error: {}\n", cudaGetErrorString(err)); \
      abort();                                                 \
    }                                                          \
  }

#define CHECK_CU(call)                       \
  {                                          \
    CUresult err = call;                     \
    if (err != CUDA_SUCCESS) {               \
      const char *err_str;                   \
      cuGetErrorString(err, &err_str);       \
      fmt::print("CU Error: {}\n", err_str); \
      abort();                               \
    }                                        \
  }

#define CHECK_NVRTC(call)                                        \
  {                                                              \
    nvrtcResult err = call;                                      \
    if (err != NVRTC_SUCCESS) {                                  \
      fmt::print("NVRTC Error: {}\n", nvrtcGetErrorString(err)); \
      abort();                                                   \
    }                                                            \
  }

namespace {

/* RAII timer that brackets a single kernel launch with cudaEvents and adds the
   elapsed nanoseconds to a referenced accumulator. Mirrors CUDATimer's ms->ns
   conversion; only the launch it wraps is measured, so host<->device transfers
   between kernels are excluded. Active only under bench. */
struct GfxKernelTimer {
  GfxKernelTimer(bool bench, uint64_t &acc) : acc_(acc), bench_(bench) {
    if (bench_) {
      cudaEventCreate(&start_);
      cudaEventCreate(&stop_);
      cudaEventRecord(start_);
    }
  }
  ~GfxKernelTimer() {
    if (bench_) {
      cudaEventRecord(stop_);
      cudaEventSynchronize(stop_);
      float ms = 0;
      cudaEventElapsedTime(&ms, start_, stop_);
      acc_ += static_cast<uint64_t>(ms * 1000000.0f);
      cudaEventDestroy(start_);
      cudaEventDestroy(stop_);
    }
  }
  uint64_t &acc_;
  bool bench_;
  cudaEvent_t start_, stop_;
};

}  // namespace

USCSimCU::USCSimCU(IF_MEM *mem, uint64_t mem_size, bool bench, int maxreg)
    : USCSimBase(mem, false) {
  if (!mem->dmi) {
    fmt::print("USCSimCU only supports DMI\n");
    abort();
  }
  h_mem_ = mem->dmi;
  mem_size_ = mem_size;
  bench_ = bench;
  maxreg_ = maxreg;
  /* Simulated image, then the quad_info array (at device_addr == mem_size_),
     the per-quad fragment-shader stack arena, then the packed depth|color
     framebuffer for the one-launch opaque path. All live in one device
     allocation so simulated addresses cover them uniformly. */
  size_t quad_info_bytes =
      static_cast<size_t>(kTotalQuadCapacity) * sizeof(gfx::GfxFSInfo);
  /* One slice per global quad slot so concurrently-running quads (the
     one-launch opaque path runs every slot at once) never share a stack. */
  size_t stack_arena_bytes =
      static_cast<size_t>(kTotalQuadCapacity) * gfx::kGfxQuadStackBytes;
  size_t packed_fb_bytes = static_cast<size_t>(640) * 480 * sizeof(uint64_t);
  gfx_stack_arena_base_ = mem_size + quad_info_bytes;
  gfx_packed_fb_base_ = gfx_stack_arena_base_ + stack_arena_bytes;
  CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_mem_),
                        sizeof(uint8_t) * mem_size + quad_info_bytes +
                            stack_arena_bytes + packed_fb_bytes));
}

USCSimCU::~USCSimCU() {
  CHECK_CUDA(cudaFree(reinterpret_cast<uint8_t *>(d_mem_)));
  if (d_gfx_count_) {
    CHECK_CUDA(cudaFree(d_gfx_count_));
  }
  if (d_gfx_counts_) {
    CHECK_CUDA(cudaFree(d_gfx_counts_));
  }
  if (d_gfx_base_) {
    CHECK_CUDA(cudaFree(d_gfx_base_));
  }
  if (d_gfx_cursor_) {
    CHECK_CUDA(cudaFree(d_gfx_cursor_));
  }
#ifdef SIMTSIM_TRACE
  if (d_trace_stats_ != 0) {
    CHECK_CUDA(cudaFree(reinterpret_cast<void *>(d_trace_stats_)));
  }
#endif
  /* Release the graphics-shader modules before the primary context. */
  gfx_kernel_cache_.clear();
  if (gfx_aot_context_) {
    CUdevice device;
    CHECK_CU(cuDeviceGet(&device, 0));
    CHECK_CU(cuDevicePrimaryCtxRelease(device));
  }
}

void USCSimCU::launch_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                                uint64_t num_threads, TraceStats *stats) {
  fmt::print(fg(fmt::color::red), "Use `launch_kernel` instead\n");
  abort();
}

static Dim3 next_block_id(Dim3 grid_dim, Dim3 curr_block_id) {
  Dim3 next_block_id = curr_block_id;
  next_block_id.x += 1;
  if (next_block_id.x >= grid_dim.x) {
    next_block_id.x = 0;
    next_block_id.y += 1;
    if (next_block_id.y >= grid_dim.y) {
      next_block_id.y = 0;
      next_block_id.z += 1;
    }
  }
  return next_block_id;
}

void USCSimCU::cuda_sim_aot(Dim3 grid_dim, Dim3 block_dim, uint64_t pc,
                            uint64_t info_ptr, uint64_t stack_base,
                            uint64_t stack_size, uint64_t arg_ptr,
                            uint64_t trampoline, uint64_t local_mem_base,
                            uint64_t local_mem_size, uint8_t *mem_base) {
  auto it = kernel_cache_.find(aot_ptx_);
  if (it == kernel_cache_.end()) {
    auto t0 = std::chrono::high_resolution_clock::now();
    it = kernel_cache_
             .emplace(aot_ptx_,
                      std::make_unique<NVPTXCompiler>(aot_ptx_, maxreg_))
             .first;
    auto t1 = std::chrono::high_resolution_clock::now();
    if (bench_) {
      fmt::print("translation_time_codegen:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                     .count());
    }
  }
  NVPTXCompiler &aot_kernel = *it->second;
  size_t num_blocks = grid_dim.x * grid_dim.y * grid_dim.z;
  uint32_t num_threads = block_dim.x * block_dim.y * block_dim.z;

  cuda::launch_init_wginfo(grid_dim, mem_base, block_dim, num_threads,
                           trampoline, arg_ptr, info_ptr, stack_base,
                           stack_size, local_mem_base, local_mem_size);

  void *args[] = {&pc, &info_ptr, &arg_ptr, &trampoline, &mem_base};
#ifdef SIMTSIM_TRACE
  /* One private column per guest warp of this launch */
  size_t warps_per_block = (num_threads + NUM_THREADS - 1) / NUM_THREADS;
  size_t trace_slots = num_blocks * warps_per_block;
  ensure_trace_stats(trace_slots);
  aot_kernel.set_trace_stats(d_trace_stats_,
                             static_cast<uint32_t>(trace_slots));
  CHECK_CUDA(cudaMemset(reinterpret_cast<void *>(d_trace_stats_), 0,
                        trace_slots * TRACE_F_COUNT * sizeof(uint64_t)));
#endif
  {
    CUDATimer timer(bench_);
    CHECK_CU(cuLaunchKernel(aot_kernel.get_kernel(), grid_dim.x, grid_dim.y,
                            grid_dim.z, block_dim.x, block_dim.y, block_dim.z,
                            0, 0, args, 0));
  }
#ifdef SIMTSIM_TRACE
  if (bench_) {
    collect_trace_stats(trace_slots);
  }
#endif
}

#ifdef SIMTSIM_TRACE
/* Size the counter buffer for the largest launch seen so far */
void USCSimCU::ensure_trace_stats(size_t num_slots) {
  static_assert(TRACE_IC_COUNT == IC_COUNT,
                "device trace layout must match TraceStats");
  if (num_slots <= trace_slot_cap_) {
    return;
  }
  if (d_trace_stats_ != 0) {
    CHECK_CUDA(cudaFree(reinterpret_cast<void *>(d_trace_stats_)));
  }
  void *ptr = nullptr;
  CHECK_CUDA(cudaMalloc(&ptr, num_slots * TRACE_F_COUNT * sizeof(uint64_t)));
  d_trace_stats_ = reinterpret_cast<CUdeviceptr>(ptr);
  trace_slot_cap_ = num_slots;
  h_trace_stats_.resize(num_slots * TRACE_F_COUNT);
}

/* Fold the per-warp columns into one set of counters on the host. The device
   side never contends on a shared location, all the reduction happens here. */
void USCSimCU::collect_trace_stats(size_t num_slots) {
  size_t words = num_slots * TRACE_F_COUNT;
  CHECK_CUDA(cudaMemcpy(h_trace_stats_.data(),
                        reinterpret_cast<void *>(d_trace_stats_),
                        words * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  std::array<uint64_t, TRACE_F_COUNT> total = {};
  for (size_t f = 0; f < TRACE_F_COUNT; f++) {
    const uint64_t *col = h_trace_stats_.data() + f * num_slots;
    uint64_t sum = 0;
    for (size_t s = 0; s < num_slots; s++) {
      sum += col[s];
    }
    total[f] = sum;
  }
  for (int i = 0; i < IC_COUNT; i++) {
    fmt::print("instr_count_{}:{}\n", i, total[TRACE_F_INSTR + i]);
  }
  for (int i = 0; i < NUM_THREADS + 1; i++) {
    fmt::print("lane_hist_{}:{}\n", i, total[TRACE_F_LANE_HIST + i]);
  }
  fmt::print("mem_warp_count:{}\n", total[TRACE_F_MEM_WARP]);
  fmt::print("mem_lane_count:{}\n", total[TRACE_F_MEM_LANE]);
  fmt::print("mem_cacheline_count:{}\n", total[TRACE_F_MEM_LINE]);
}
#endif

void USCSimCU::launch_kernel(uint64_t kernel_pc, uint64_t info_ptr,
                             uint64_t stack_base, uint64_t stack_size,
                             Dim3 gridDim, Dim3 blockDim, uint64_t arg_ptr,
                             uint64_t trampoline, uint64_t local_mem_base,
                             uint64_t local_mem_size, bool aot) {
  if (aot) {
    cuda_sim_aot(gridDim, blockDim, kernel_pc, info_ptr, stack_base, stack_size,
                 arg_ptr, trampoline, local_mem_base, local_mem_size,
                 reinterpret_cast<uint8_t *>(d_mem_));
  } else {
    CUDATimer timer(bench_);
    cuda::launch_cuda_sim(gridDim, blockDim, kernel_pc, info_ptr, arg_ptr,
                          trampoline, stack_base, stack_size, local_mem_base,
                          local_mem_size, reinterpret_cast<uint8_t *>(d_mem_),
                          stack_remapper_);
  }
}

void USCSimCU::launch_gfx_workgroup(uint64_t kernel_pc, uint64_t info_ptr,
                                    uint64_t num_threads,
                                    uint64_t internal_fb_base) {
  Dim3 grid_dim = {1, 1, 1};
  Dim3 block_dim = {static_cast<uint32_t>(num_threads), 1, 1};
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  cuda::launch_cuda_sim_gfx(
      grid_dim, block_dim, kernel_pc, info_ptr, internal_fb_base,
      reinterpret_cast<uint8_t *>(d_mem_), stack_remapper_);
}

void USCSimCU::launch_gfx_vs_batch(uint64_t vs_entry, uint64_t info_base,
                                   uint32_t num_workgroups, uint32_t wg_size,
                                   uint64_t indices_count) {
  if (num_workgroups == 0) {
    return;
  }
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  cuda::launch_cuda_sim_gfx_vs_batch(
      vs_entry, info_base, static_cast<uint64_t>(sizeof(gfx::GfxVSInfo)),
      num_workgroups, wg_size, indices_count,
      reinterpret_cast<uint8_t *>(d_mem_), stack_remapper_);
}

uint32_t USCSimCU::gfx_quad_info_capacity() const { return kGfxQuadCapacity; }

void USCSimCU::ensure_gfx_batch_buffers() {
  if (d_gfx_count_ == nullptr) {
    CHECK_CUDA(
        cudaMalloc(reinterpret_cast<void **>(&d_gfx_count_), sizeof(uint32_t)));
  }
}

void USCSimCU::ensure_gfx_prim_buffers(uint64_t prim_count) {
  if (prim_count <= d_gfx_prim_cap_) {
    return;
  }
  if (d_gfx_counts_) {
    CHECK_CUDA(cudaFree(d_gfx_counts_));
  }
  if (d_gfx_base_) {
    CHECK_CUDA(cudaFree(d_gfx_base_));
  }
  if (d_gfx_cursor_) {
    CHECK_CUDA(cudaFree(d_gfx_cursor_));
  }
  size_t bytes = prim_count * sizeof(uint32_t);
  CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_gfx_counts_), bytes));
  CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_gfx_base_), bytes));
  CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_gfx_cursor_), bytes));
  d_gfx_prim_cap_ = prim_count;
}

void USCSimCU::launch_gfx_binning(uint64_t prim_count, uint32_t draw_type,
                                  uint64_t index_base, uint64_t pos_base,
                                  uint64_t viss_base, uint32_t cull_face,
                                  uint32_t front_ccw) {
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  cuda::launch_gfx_binning(prim_count, draw_type, index_base, pos_base,
                           viss_base, cull_face, front_ccw,
                           reinterpret_cast<uint8_t *>(d_mem_));
}

void USCSimCU::launch_gfx_binning_block(uint64_t prim_count, uint32_t draw_type,
                                        uint64_t index_base, uint64_t pos_base,
                                        uint64_t viss_base, uint32_t cull_face,
                                        uint32_t front_ccw) {
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  cuda::launch_gfx_binning_block(prim_count, draw_type, index_base, pos_base,
                                 viss_base, cull_face, front_ccw,
                                 reinterpret_cast<uint8_t *>(d_mem_));
}

uint32_t USCSimCU::launch_gfx_rasterize_prim(
    uint64_t prim_id, uint32_t draw_type, uint64_t index_base,
    uint64_t pos_base, uint64_t viss_base, uint64_t gfxstate_addr) {
  ensure_gfx_batch_buffers();
  CHECK_CUDA(cudaMemset(d_gfx_count_, 0, sizeof(uint32_t)));
  {
    GfxKernelTimer timer(bench_, gfx_kernel_ns_);
    cuda::launch_gfx_rasterize(
        prim_id, draw_type, index_base, pos_base, viss_base, gfxstate_addr,
        gfx_quad_info_base(), static_cast<uint32_t>(sizeof(gfx::GfxFSInfo)),
        kGfxQuadCapacity, d_gfx_count_, gfx_stack_arena_base_,
        reinterpret_cast<uint8_t *>(d_mem_));
  }
  uint32_t count = 0;
  CHECK_CUDA(cudaMemcpy(&count, d_gfx_count_, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  return count < kGfxQuadCapacity ? count : kGfxQuadCapacity;
}

void USCSimCU::launch_gfx_rasterize_all(uint64_t prim_count, uint32_t draw_type,
                                        uint64_t index_base, uint64_t pos_base,
                                        uint64_t viss_base,
                                        uint64_t gfxstate_addr,
                                        std::vector<uint32_t> &base,
                                        std::vector<uint32_t> &count) {
  base.assign(prim_count, 0);
  count.assign(prim_count, 0);
  if (prim_count == 0) {
    return;
  }
  ensure_gfx_batch_buffers();
  ensure_gfx_prim_buffers(prim_count);

  uint32_t stride = static_cast<uint32_t>(sizeof(gfx::GfxFSInfo));
  uint8_t *mem = reinterpret_cast<uint8_t *>(d_mem_);

  /* Count pass: tally covered quads per primitive. */
  CHECK_CUDA(cudaMemset(d_gfx_counts_, 0, prim_count * sizeof(uint32_t)));
  {
    GfxKernelTimer timer(bench_, gfx_kernel_ns_);
    cuda::launch_gfx_rasterize_all(
        prim_count, draw_type, index_base, pos_base, viss_base, gfxstate_addr,
        gfx_quad_info_base(), stride, kTotalQuadCapacity, d_gfx_counts_,
        nullptr, nullptr, /*fill=*/0, gfx_stack_arena_base_, mem);
  }

  std::vector<uint32_t> raw(prim_count);
  CHECK_CUDA(cudaMemcpy(raw.data(), d_gfx_counts_,
                        prim_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));

  /* Prefix-sum into per-primitive base offsets, clamped to arena capacity;
     quads beyond capacity are dropped. */
  uint64_t prefix = 0;
  for (uint64_t p = 0; p < prim_count; p++) {
    uint32_t b = prefix < kTotalQuadCapacity ? static_cast<uint32_t>(prefix)
                                             : kTotalQuadCapacity;
    base[p] = b;
    uint32_t room = kTotalQuadCapacity - b;
    count[p] = raw[p] < room ? raw[p] : room;
    prefix += raw[p];
  }

  /* Fill pass: write the GfxFSInfo records grouped by primitive. */
  CHECK_CUDA(cudaMemcpy(d_gfx_base_, base.data(), prim_count * sizeof(uint32_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_gfx_cursor_, 0, prim_count * sizeof(uint32_t)));
  {
    GfxKernelTimer timer(bench_, gfx_kernel_ns_);
    cuda::launch_gfx_rasterize_all(
        prim_count, draw_type, index_base, pos_base, viss_base, gfxstate_addr,
        gfx_quad_info_base(), stride, kTotalQuadCapacity, d_gfx_counts_,
        d_gfx_base_, d_gfx_cursor_, /*fill=*/1, gfx_stack_arena_base_, mem);
  }
}

void USCSimCU::launch_gfx_fs_batch(uint64_t fs_entry, uint64_t info_base,
                                   uint32_t num_quads, uint64_t packed_base,
                                   bool atomic) {
  if (num_quads == 0) {
    return;
  }
  ensure_gfx_batch_buffers();
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  cuda::launch_cuda_sim_gfx_batch(
      fs_entry, info_base, static_cast<uint64_t>(sizeof(gfx::GfxFSInfo)),
      num_quads, packed_base, atomic ? 1u : 0u,
      reinterpret_cast<uint8_t *>(d_mem_), stack_remapper_);
}

void USCSimCU::launch_gfx_pack(uint64_t packed_base, uint64_t color_base,
                               uint64_t zs_base) {
  cuda::launch_gfx_pack(packed_base, color_base, zs_base,
                        reinterpret_cast<uint8_t *>(d_mem_));
}

void USCSimCU::launch_gfx_resolve(uint64_t packed_base, uint64_t color_base,
                                  uint64_t zs_base) {
  cuda::launch_gfx_resolve(packed_base, color_base, zs_base,
                           reinterpret_cast<uint8_t *>(d_mem_));
}

/* Use the device primary context the CUDA runtime uses for d_mem_ and the
   fixed-function kernels, so AOT modules interleave with no cross-context
   faults. */
void USCSimCU::ensure_gfx_aot_context() {
  if (gfx_aot_context_ != nullptr) {
    return;
  }
  CHECK_CU(cuInit(0));
  CUdevice device;
  CHECK_CU(cuDeviceGet(&device, 0));
  CHECK_CU(cuDevicePrimaryCtxRetain(&gfx_aot_context_, device));
  CHECK_CU(cuCtxSetCurrent(gfx_aot_context_));
}

NVPTXCompiler &USCSimCU::get_gfx_kernel(const std::string &shader_ptx) {
  ensure_gfx_aot_context();
  auto it = gfx_kernel_cache_.find(shader_ptx);
  if (it == gfx_kernel_cache_.end()) {
    auto t0 = std::chrono::high_resolution_clock::now();
    it = gfx_kernel_cache_
             .emplace(shader_ptx, std::make_unique<NVPTXCompiler>(
                                      shader_ptx, maxreg_,
                                      /*gfx=*/true, gfx_aot_context_))
             .first;
    auto t1 = std::chrono::high_resolution_clock::now();
    if (bench_) {
      fmt::print("translation_time_codegen:{}\n",
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                     .count());
    }
  }
  return *it->second;
}

/* Translate ahead of the draw so vs_time/fs_time exclude the compile (still
   reported as translation_time_codegen by get_gfx_kernel). */
void USCSimCU::compile_gfx_shader(const std::string &shader_ptx) {
  get_gfx_kernel(shader_ptx);
}

void USCSimCU::launch_gfx_workgroup_aot(const std::string &shader_ptx,
                                        uint64_t kernel_pc, uint64_t info_ptr,
                                        uint64_t num_threads,
                                        uint64_t internal_fb_base) {
  NVPTXCompiler &kern = get_gfx_kernel(shader_ptx);
  CUfunction fn = kern.get_function("aot_sim_gfx");
  uint8_t *mem = reinterpret_cast<uint8_t *>(d_mem_);
  void *args[] = {&kernel_pc, &info_ptr, &internal_fb_base, &mem};
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  CHECK_CU(cuLaunchKernel(fn, 1, 1, 1, static_cast<unsigned>(num_threads), 1, 1,
                          0, 0, args, 0));
}

void USCSimCU::launch_gfx_vs_batch_aot(const std::string &shader_ptx,
                                       uint64_t vs_entry, uint64_t info_base,
                                       uint32_t num_workgroups,
                                       uint32_t wg_size,
                                       uint64_t indices_count) {
  if (num_workgroups == 0) {
    return;
  }
  NVPTXCompiler &kern = get_gfx_kernel(shader_ptx);
  CUfunction fn = kern.get_function("aot_sim_gfx_vs_batch");
  uint64_t info_stride = sizeof(gfx::GfxVSInfo);
  uint8_t *mem = reinterpret_cast<uint8_t *>(d_mem_);
  void *args[] = {&vs_entry, &info_base, &info_stride, &indices_count, &mem};
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  CHECK_CU(
      cuLaunchKernel(fn, num_workgroups, 1, 1, wg_size, 1, 1, 0, 0, args, 0));
}

void USCSimCU::launch_gfx_fs_batch_aot(const std::string &shader_ptx,
                                       uint64_t fs_entry, uint64_t info_base,
                                       uint32_t num_quads, uint64_t packed_base,
                                       bool atomic) {
  if (num_quads == 0) {
    return;
  }
  ensure_gfx_batch_buffers();
  NVPTXCompiler &kern = get_gfx_kernel(shader_ptx);
  CUfunction fn = kern.get_function("aot_sim_gfx_batch");
  uint64_t info_stride = sizeof(gfx::GfxFSInfo);
  uint8_t *mem = reinterpret_cast<uint8_t *>(d_mem_);
  unsigned grid = (num_quads + kQuadsPerBlock - 1) / kQuadsPerBlock;
  unsigned block = kQuadsPerBlock * 4;
  uint32_t rop_atomic = atomic ? 1u : 0u;
  void *args[] = {&fs_entry,    &info_base,  &info_stride, &num_quads,
                  &packed_base, &rop_atomic, &mem};
  GfxKernelTimer timer(bench_, gfx_kernel_ns_);
  CHECK_CU(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, 0, args, 0));
}

void USCSimCU::device_synchronize() { CHECK_CUDA(cudaDeviceSynchronize()); }

void USCSimCU::reset_gfx_kernel_timer() { gfx_kernel_ns_ = 0; }

uint64_t USCSimCU::gfx_kernel_ns() const { return gfx_kernel_ns_; }

void USCSimCU::load_mem(const uint8_t *host_ptr, size_t size,
                        uint64_t device_addr) {
  CHECK_CUDA(cudaMemcpy(reinterpret_cast<uint8_t *>(d_mem_) + device_addr,
                        host_ptr, size, cudaMemcpyHostToDevice));
}

void USCSimCU::unload_mem(uint8_t *host_ptr, size_t size,
                          uint64_t device_addr) {
  CHECK_CUDA(cudaMemcpy(host_ptr,
                        reinterpret_cast<uint8_t *>(d_mem_) + device_addr, size,
                        cudaMemcpyDeviceToHost));
}

void USCSimCU::set_aot_ptx(const std::string &code) { aot_ptx_ = code; }

void USCSimCU::set_stack_remapper(const StackRemapper &r) {
  stack_remapper_.enable = r.enable;
  stack_remapper_.stack_start = r.stack_start;
  stack_remapper_.stack_end = r.stack_end;
  stack_remapper_.bit_width_stack = r.bit_width_stack;
  stack_remapper_.mask_stack = r.mask_stack;
  stack_remapper_.bit_width_tid = r.bit_width_tid;
  stack_remapper_.mask_tid = r.mask_tid;
  stack_remapper_.mask_base = r.mask_base;
}

static std::string get_cuda_include_path() {
  const char *cuda_path = std::getenv("CUDA_PATH");
  if (!cuda_path) {
    fmt::print("CUDA_PATH not set\n");
    abort();
  }
  return std::string("-I") + cuda_path + "/include";
}

NVPTXCompiler::NVPTXCompiler(const std::string &aot_ptx, int maxreg, bool gfx,
                             CUcontext shared_ctx) {
  CHECK_CU(cuInit(0));
  if (shared_ctx != nullptr) {
    context_ = shared_ctx;
    owns_context_ = false;
    CHECK_CU(cuCtxSetCurrent(context_));
  } else {
    CUdevice device;
    CHECK_CU(cuDeviceGet(&device, 0));
    CHECK_CU(cuCtxCreate(&context_, 0, device));
    owns_context_ = true;
  }

  /* aot_gfx.cu is self-contained; aot_sim.cu needs thread_context.h/types.h. */
  const char *driver_src = gfx ? reinterpret_cast<const char *>(aot_gfx_cu)
                               : reinterpret_cast<const char *>(aot_sim_cu);
  unsigned int driver_len = gfx ? aot_gfx_cu_len : aot_sim_cu_len;
  const char *driver_name = gfx ? "aot_gfx.cu" : "aot_sim.cu";
  std::string driver_str(driver_src, driver_len);
  std::string thread_context_str(
      reinterpret_cast<const char *>(thread_context_h), thread_context_h_len);
  std::string wginfo_str(reinterpret_cast<const char *>(types_h), types_h_len);

  /* Compile dispatch driver to ptx */
  const char *headers[] = {thread_context_str.c_str(), wginfo_str.c_str()};
  const char *include_names[] = {"thread_context.h", "types.h"};
  nvrtcProgram prog;
  if (gfx) {
    CHECK_NVRTC(nvrtcCreateProgram(&prog, driver_str.c_str(), driver_name, 0,
                                   nullptr, nullptr));
  } else {
    CHECK_NVRTC(nvrtcCreateProgram(&prog, driver_str.c_str(), driver_name, 2,
                                   headers, include_names));
  }
  std::string include_opt = get_cuda_include_path();
  std::string arch_opt = std::string("-arch=compute_") + SIMTSIM_CUDA_ARCH;
  std::string maxreg_opt =
      std::string("-maxrregcount=") + std::to_string(maxreg);
  std::string warp_opt =
      std::string("-DSIMTSIM_WARP_SIZE=") + std::to_string(NUM_THREADS);
  std::vector<const char *> opts = {"-rdc=true",  arch_opt.c_str(),
                                    "-std=c++20", include_opt.c_str(),
                                    "-lineinfo",  warp_opt.c_str()};
#ifdef SIMTSIM_TRACE
  opts.push_back("-DSIMTSIM_TRACE");
#endif
  if (maxreg > 0) {
    opts.push_back(maxreg_opt.c_str());
  }
  nvrtcResult res =
      nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
  if (res != NVRTC_SUCCESS) {
    size_t logSize;
    nvrtcGetProgramLogSize(prog, &logSize);
    std::vector<char> log(logSize);
    nvrtcGetProgramLog(prog, log.data());
    fmt::print("NVRTC Error:\n{}\n", log.data());
    abort();
  }

  /* Extract ptx */
  size_t ptx_size;
  CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptx_size));
  std::string nvrtc_ptx_str(ptx_size, '\0');
  CHECK_NVRTC(nvrtcGetPTX(prog, &nvrtc_ptx_str[0]));
  CHECK_NVRTC(nvrtcDestroyProgram(&prog));

  /* CU JIT link */
  CUlinkState link_state;
  int arch_int = std::stoi(SIMTSIM_CUDA_ARCH);
  std::vector<CUjit_option> jit_opts = {CU_JIT_OPTIMIZATION_LEVEL,
                                        CU_JIT_TARGET};
  std::vector<void *> jit_opt_vals = {(void *)(uintptr_t)4,
                                      (void *)(uintptr_t)arch_int};
  if (maxreg > 0) {
    jit_opts.push_back(CU_JIT_MAX_REGISTERS);
    jit_opt_vals.push_back((void *)(uintptr_t)maxreg);
  }
  CHECK_CU(cuLinkCreate(static_cast<unsigned>(jit_opts.size()), jit_opts.data(),
                        jit_opt_vals.data(), &link_state));
  std::string driver_ptx_name = std::string(driver_name) + ".ptx";
  CHECK_CU(cuLinkAddData(
      link_state, CU_JIT_INPUT_PTX, (void *)nvrtc_ptx_str.c_str(),
      nvrtc_ptx_str.size() + 1, driver_ptx_name.c_str(), 0, nullptr, nullptr));
  CHECK_CU(cuLinkAddData(link_state, CU_JIT_INPUT_PTX, (void *)aot_ptx.c_str(),
                         aot_ptx.size() + 1, "aot_ptx.ptx", 0, nullptr,
                         nullptr));
  void *cubin_out;
  size_t cubin_size;
  CHECK_CU(cuLinkComplete(link_state, &cubin_out, &cubin_size));

  /* Compute exposes one "aot_sim" entry; gfx entries are fetched via
     get_function. */
  CHECK_CU(cuModuleLoadData(&module_, cubin_out));
  CHECK_CU(cuLinkDestroy(link_state));
  if (!gfx) {
    CHECK_CU(cuModuleGetFunction(&kernel_, module_, "aot_sim"));
  }
}

#ifdef SIMTSIM_TRACE
void NVPTXCompiler::set_trace_stats(CUdeviceptr stats, uint32_t num_slots) {
  if (trace_stats_sym_ == 0) {
    size_t sym_size;
    CHECK_CU(cuModuleGetGlobal(&trace_stats_sym_, &sym_size, module_,
                               "g_trace_stats"));
    CHECK_CU(cuModuleGetGlobal(&trace_slots_sym_, &sym_size, module_,
                               "g_trace_num_slots"));
  }
  CHECK_CU(cuMemcpyHtoD(trace_stats_sym_, &stats, sizeof(stats)));
  CHECK_CU(cuMemcpyHtoD(trace_slots_sym_, &num_slots, sizeof(num_slots)));
}
#endif

NVPTXCompiler::~NVPTXCompiler() {
  CHECK_CU(cuModuleUnload(module_));
  if (owns_context_) {
    CHECK_CU(cuCtxDestroy(context_));
  }
}

CUfunction &NVPTXCompiler::get_kernel() { return kernel_; }

CUfunction NVPTXCompiler::get_function(const char *name) {
  auto it = fn_cache_.find(name);
  if (it != fn_cache_.end()) {
    return it->second;
  }
  CUfunction fn;
  CHECK_CU(cuModuleGetFunction(&fn, module_, name));
  fn_cache_.emplace(name, fn);
  return fn;
}

CUDATimer::CUDATimer(bool bench) {
  bench_ = bench;
  if (bench_) {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
  }
}

CUDATimer::~CUDATimer() {
  if (bench_) {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    uint64_t nanoseconds = static_cast<uint64_t>(milliseconds * 1000000.0f);
    fmt::print("kernel_time:{}\n", nanoseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
}
