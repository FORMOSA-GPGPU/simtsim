#include "gfxemu.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "bin_raster_sim.h"
#include "if_mem.h"
#include "pix_raster_sim.h"
#include "uscsim.h"
#include "util.h"
#ifdef SIMTSIM_CUDA
#include "core/uscsim_cu.h"
#endif

namespace gfx {
static constexpr uint32_t kVertexWorkgroupSize = 256;
/* Per-bin internal framebuffer tile: 32x32 pixels, 8 bytes each (depth|color)
 */
static constexpr uint64_t kInternalFbBytes = 32 * 32 * sizeof(uint64_t);

GfxEmu::GfxEmu(size_t mem_size, SimDeviceConfig config)
    : vertex_shader_(nullptr),
      fragment_shader_(nullptr),
      gfxstate_addr_(0),
      vs_info_base_(0),
      fs_info_base_(0),
      ct_(config.ct),
      aot_(config.aot),
      bench_(config.bench),
      mt2_(config.mt2) {
  check_warp_size();
  mem_ = std::make_unique<uint8_t[]>(mem_size);
  dmi = mem_.get();
  mem_size_ = mem_size;
  /* In GPU modes the shaders are CUDA-AOT (PTX, not CPU functions), so the
     host-side fallback simulators run interpreted. */
  bool gpu_gfx = config.cuda_vs || config.cuda_vsfs || config.cuda_full;
  bool cpu_aot = config.aot && !gpu_gfx;
  if (mt2_) {
    int threads = config.num_threads > 0
                      ? config.num_threads
                      : static_cast<int>(std::thread::hardware_concurrency());
    if (threads == 0) {
      threads = 1;
    }
    vs_thread_pool_ = std::make_unique<BS::thread_pool<>>(
        threads, [threads](std::optional<std::size_t> opt_index) {
          if (opt_index.has_value()) {
            std::size_t index = opt_index.value();
            std::vector<bool> affinity_mask(threads, false);
            affinity_mask[index] = true;
            BS::this_thread::set_os_thread_affinity(affinity_mask);
          }
        });
    for (int i = 0; i < threads; i++) {
      vs_usc_arr_.emplace_back(USCSim(this, mem_size, this, this, config.simd,
                                      config.ct, cpu_aot, config.bench));
    }
  } else {
    vs_usc_ = std::make_unique<USCSim>(this, mem_size, this, this, config.simd,
                                       config.ct, cpu_aot, config.bench);
  }
  fs_usc_ = std::make_unique<USCSim>(this, mem_size, this, this, config.simd,
                                     config.ct, cpu_aot, config.bench);
  if (config.debug && !mt2_) {
    rsp_stub_ = std::make_unique<RSPStub>(mem_size, 9981, false);
    vs_usc_->set_debug_hook(rsp_stub_.get());
    rsp_stub_->set_debug_if(vs_usc_.get());
  }
  bin_raster_ = std::make_unique<BinRasterSim>(this);
  pix_raster_ = std::make_unique<PixRasterSim>(fs_usc_.get(), this, bench_);
  render_output_ = std::make_unique<RenderOutputSim>(this);
  texture_unit_ = std::make_unique<TextureSim>(this);
#ifdef SIMTSIM_CUDA
  cuda_vs_ = config.cuda_vs;
  cuda_vsfs_ = config.cuda_vsfs;
  cuda_full_ = config.cuda_full;
  binblk_ = config.binblk;
  if (cuda_vs_ || cuda_vsfs_ || cuda_full_) {
    /* dmi is already set above, which USCSimCU requires */
    gpu_usc_ =
        std::make_unique<USCSimCU>(this, mem_size, config.bench, config.maxreg);
  }
  if (cuda_vsfs_) {
    /* Push each quad's GfxFSInfo to VRAM, then run it as one CUDA block whose
       ROP writes the per-bin internal framebuffer tile. */
    pix_raster_->set_fragment_launcher(
        [this](uint64_t fs_entry, uint64_t info_addr) {
          to_device(info_addr, sizeof(GfxFSInfo));
          if (aot_) {
            gpu_usc_->launch_gfx_workgroup_aot(fs_ptx_, fs_entry, info_addr, 4,
                                               internal_fb_base_);
          } else {
            gpu_usc_->launch_gfx_workgroup(fs_entry, info_addr, 4,
                                           internal_fb_base_);
          }
        });
  }
#endif
}

GfxEmu::~GfxEmu() = default;

static void store_to_mem(IF_MEM *mem, uint64_t addr, size_t size,
                         const void *data) {
  for (size_t i = 0; i < size; i++) {
    mem->sb(addr + i, reinterpret_cast<const uint8_t *>(data)[i]);
  }
}

static void load_shader(IF_MEM *mem, Program *shader) {
  for (auto &pseg : shader->get_reader().segments) {
    if (pseg->get_type() == ELFIO::PT_LOAD) {
      uint8_t *data = const_cast<uint8_t *>(
          reinterpret_cast<const uint8_t *>(pseg->get_data()));
      size_t size = pseg->get_file_size();
      uint64_t addr = pseg->get_virtual_address();
      store_to_mem(mem, addr, size, data);
    }
  }
}

void GfxEmu::setup(Program *vs, Program *fs, GfxState *gfx_state,
                   uint64_t gfxstate_addr, uint64_t vs_info_base,
                   uint64_t fs_info_base, uint64_t color_base, uint64_t zs_base,
                   uint64_t internal_fb_base, uint64_t stack_base) {
  vertex_shader_ = vs;
  fragment_shader_ = fs;
  if (ct_) {
    if (mt2_) {
      for (auto &usc : vs_usc_arr_) {
        usc.set_ct_cache(vs->get_ct_cache());
      }
    } else {
      vs_usc_->set_ct_cache(vs->get_ct_cache());
    }
    fs_usc_->set_ct_cache(fs->get_ct_cache());
  }
  bool gpu_gfx = false;
#ifdef SIMTSIM_CUDA
  gpu_gfx = cuda_vs_ || cuda_vsfs_ || cuda_full_;
#endif
  /* The scalar AOT cache only exists for CPU-translated programs. */
  if (aot_ && !gpu_gfx) {
    if (mt2_) {
      for (auto &usc : vs_usc_arr_) {
        usc.set_aot_cache(vs->get_aot_cache());
      }
    } else {
      vs_usc_->set_aot_cache(vs->get_aot_cache());
    }
    fs_usc_->set_aot_cache(fs->get_aot_cache());
  }
#ifdef SIMTSIM_CUDA
  /* Cache the translated shader PTX so the AOT graphics launches reuse it. */
  if (aot_ && gpu_gfx) {
    vs_ptx_ = vs->get_ptx_code();
    fs_ptx_ = fs->get_ptx_code();
    /* Translate now so per-draw vs_time/fs_time exclude the compile. The VS
       runs on the GPU in every mode; the FS only in cuda_vsfs/cuda_full (plain
       cuda_vs runs it on the CPU). */
    gpu_usc_->compile_gfx_shader(vs_ptx_);
    if (cuda_vsfs_ || cuda_full_) {
      gpu_usc_->compile_gfx_shader(fs_ptx_);
    }
  }
#endif
  gfx_state_ = *gfx_state;
  store_to_mem(this, gfxstate_addr, sizeof(GfxState), gfx_state);
  gfxstate_addr_ = gfxstate_addr;
  vs_info_base_ = vs_info_base;
  fs_info_base_ = fs_info_base;
  color_base_ = color_base;
  zs_base_ = zs_base;
  internal_fb_base_ = internal_fb_base;
  stack_base_ = stack_base;

  for (int i = 0; i < 8; i++) {
    texture_unit_->setup(i, &gfx_state->tex_state[i]);
  }
}

void GfxEmu::load_internal_fb(int bin_id) {
  uint64_t stride = 640;
  uint64_t start_y = bin_id / 20;
  uint64_t start_x = bin_id % 20;
  for (int j = 0; j < 32; j++) {
    for (int i = 0; i < 32; i++) {
      uint64_t ext_offset =
          ((start_y * 32 + j) * stride + start_x * 32 + i) * sizeof(uint32_t);
      /* Read color and z/s and interleave into 64-bit value */
      uint32_t color = lw(color_base_ + ext_offset);
      uint32_t zs = lw(zs_base_ + ext_offset);
      uint64_t compact_fb = static_cast<uint64_t>(zs) << 32 | color;
      uint64_t offset = (j * 32 + i) * sizeof(uint64_t);
      sd(internal_fb_base_ + offset, compact_fb);
    }
  }
}

void GfxEmu::store_internal_fb(int bin_id) {
  uint64_t stride = 640;
  uint64_t start_y = bin_id / 20;
  uint64_t start_x = bin_id % 20;
  for (int j = 0; j < 32; j++) {
    for (int i = 0; i < 32; i++) {
      uint64_t offset = (j * 32 + i) * sizeof(uint64_t);
      uint64_t compact_fb = ld(internal_fb_base_ + offset);
      uint32_t color = static_cast<uint32_t>(compact_fb);
      uint32_t zs = static_cast<uint32_t>(compact_fb >> 32);
      uint64_t ext_offset =
          ((start_y * 32 + j) * stride + start_x * 32 + i) * sizeof(uint32_t);
      sw(color_base_ + ext_offset, color);
      sw(zs_base_ + ext_offset, zs);
    }
  }
}

void GfxEmu::launch_vs_workgroups(size_t usc_id, uint64_t first_workgroup,
                                  uint64_t num_workgroups,
                                  uint64_t indices_count) {
  USCSim *usc = mt2_ ? &vs_usc_arr_[usc_id] : vs_usc_.get();
  uint64_t info_addr = vs_info_base_ + usc_id * sizeof(GfxVSInfo);
  /* Each batch owns a disjoint stack slice; stack_base is the slice top because
     the shader grows the stack down (sp = stack_base - (mhartid << 8)). */
  GfxVSInfo vs_info = {
      .gfx_state_addr = gfxstate_addr_,
      .stack_base = stack_base_ + (usc_id + 1) * kGfxVsWgStackBytes,
      .wg_id = 0,
      .wg_size = kVertexWorkgroupSize,
  };
  for (uint64_t i = 0; i < num_workgroups; i++) {
    uint64_t workgroup = first_workgroup + i;
    uint64_t vertex_base = workgroup * kVertexWorkgroupSize;
    vs_info.wg_id = static_cast<uint32_t>(workgroup);
    store_to_mem(this, info_addr, sizeof(GfxVSInfo), &vs_info);
    uint64_t remaining_vertices = indices_count - vertex_base;
    uint64_t num_threads = remaining_vertices < kVertexWorkgroupSize
                               ? remaining_vertices
                               : kVertexWorkgroupSize;
    usc->launch_workgroup(vertex_shader_->get_entry(), info_addr, num_threads);
  }
}

#ifdef SIMTSIM_CUDA
void GfxEmu::to_device(uint64_t addr, size_t size) {
  gpu_usc_->load_mem(mem_.get() + addr, size, addr);
}

void GfxEmu::from_device(uint64_t addr, size_t size) {
  gpu_usc_->unload_mem(mem_.get() + addr, size, addr);
}

bool GfxEmu::overlaps_framebuffer(uint64_t addr, size_t size) const {
  uint64_t fb_bytes = static_cast<uint64_t>(640) * 480 * sizeof(uint32_t);
  uint64_t end = addr + size;
  auto hits = [&](uint64_t base) {
    return addr < base + fb_bytes && base < end;
  };
  return hits(color_base_) || hits(zs_base_);
}

void GfxEmu::sync_packed_from_fb() {
  if (!fb_dirty_) {
    return;
  }
  gpu_usc_->launch_gfx_pack(gpu_usc_->gfx_packed_fb_base(), color_base_,
                            zs_base_);
  fb_dirty_ = false;
}

void GfxEmu::sync_fb_from_packed() {
  if (!packed_dirty_) {
    return;
  }
  gpu_usc_->launch_gfx_resolve(gpu_usc_->gfx_packed_fb_base(), color_base_,
                               zs_base_);
  packed_dirty_ = false;
}

/* Run every vertex-shader workgroup on the GPU. Plain `cuda_vs` mode
   bulk-copies inputs to VRAM and pulls the whole image back for the CPU stages;
   cuda_full keeps everything resident, so neither transfer is needed. */
void GfxEmu::dispatch_vs_cuda(uint64_t num_workgroups, uint64_t indices_count,
                              bool keep_on_device) {
  if (!cuda_full_) {
    to_device(0, mem_size_);
  }
  if (num_workgroups == 0) {
    if (!keep_on_device) {
      from_device(0, mem_size_);
    }
    return;
  }
  /* All workgroups run in one grid launch: build the per-workgroup GfxVSInfo
     array (one record per block, indexed by blockIdx) and upload it once. Each
     workgroup owns a disjoint stack slice from the device stack arena (free
     during the VS stage, which precedes the FS arena use on the same stream);
     stack_base is the slice top because the shader grows the stack down. */
  uint64_t arena_base = gpu_usc_->gfx_stack_arena_base();
  uint64_t info_base = gpu_usc_->gfx_quad_info_base();
  /* Each workgroup borrows a 64KB slice of the device stack arena; ensure the
     whole set fits (the arena ends where the packed framebuffer begins). */
  uint64_t arena_bytes = gpu_usc_->gfx_packed_fb_base() - arena_base;
  assert((num_workgroups + 1) * kGfxVsWgStackBytes <= arena_bytes &&
         "VS workgroup stacks exceed the device stack arena");
  std::vector<GfxVSInfo> vs_infos(num_workgroups);
  for (uint64_t wg = 0; wg < num_workgroups; wg++) {
    vs_infos[wg] = {
        .gfx_state_addr = gfxstate_addr_,
        .stack_base = arena_base + (wg + 1) * kGfxVsWgStackBytes,
        .wg_id = static_cast<uint32_t>(wg),
        .wg_size = kVertexWorkgroupSize,
    };
  }
  gpu_usc_->load_mem(reinterpret_cast<const uint8_t *>(vs_infos.data()),
                     vs_infos.size() * sizeof(GfxVSInfo), info_base);
  if (aot_) {
    gpu_usc_->launch_gfx_vs_batch_aot(vs_ptx_, vertex_shader_->get_entry(),
                                      info_base,
                                      static_cast<uint32_t>(num_workgroups),
                                      kVertexWorkgroupSize, indices_count);
  } else {
    gpu_usc_->launch_gfx_vs_batch(vertex_shader_->get_entry(), info_base,
                                  static_cast<uint32_t>(num_workgroups),
                                  kVertexWorkgroupSize, indices_count);
  }
  if (!keep_on_device) {
    from_device(0, mem_size_);
  }
}

void GfxEmu::shader_to_device(Program *shader) {
  for (auto &pseg : shader->get_reader().segments) {
    if (pseg->get_type() == ELFIO::PT_LOAD) {
      to_device(pseg->get_virtual_address(), pseg->get_file_size());
    }
  }
}

/* Full GPU pipeline. The vertex shader output stays in VRAM and feeds the GPU
   binning and rasterization kernels; each primitive's fragment quads run in one
   batched launch, primitives stay sequential so ROP ordering is preserved. */
void GfxEmu::draw_arrays_cuda_full(DrawType draw_type, uint64_t indices_count) {
  load_shader(this, vertex_shader_);
  uint64_t num_workgroups =
      (indices_count + kVertexWorkgroupSize - 1) / kVertexWorkgroupSize;
  /* Driver buffers are already in VRAM (write_mem); only the host-built shader
     code and GfxState need pushing. The framebuffer stays resident in VRAM. */
  gpu_usc_->reset_gfx_kernel_timer();
  shader_to_device(vertex_shader_);
  to_device(gfxstate_addr_, sizeof(GfxState));
  dispatch_vs_cuda(num_workgroups, indices_count, /*keep_on_device=*/true);
  uint64_t vs_ns = gpu_usc_->gfx_kernel_ns();

  uint64_t prim_count = indices_count / 3;
  uint64_t pos_base = gfx_state_.varying_slot_pos[0].base;
  uint32_t dtype = static_cast<uint32_t>(draw_type);
  /* Each fixed-function stage is timed separately (kernel-only) through the GPU
     accumulator: reset before the stage, read after. */
  gpu_usc_->reset_gfx_kernel_timer();
  if (binblk_) {
    gpu_usc_->launch_gfx_binning_block(
        prim_count, dtype, 0, pos_base, gfx_state_.VisS_base,
        static_cast<uint32_t>(gfx_state_.cull_face), gfx_state_.front_ccw);
  } else {
    gpu_usc_->launch_gfx_binning(
        prim_count, dtype, 0, pos_base, gfx_state_.VisS_base,
        static_cast<uint32_t>(gfx_state_.cull_face), gfx_state_.front_ccw);
  }
  uint64_t binning_ns = gpu_usc_->gfx_kernel_ns();

  /* Push only the FS segments (it may share the code region with the VS, whose
     output is already resident). */
  load_shader(this, fragment_shader_);
  shader_to_device(fragment_shader_);

  /* Rasterize all primitives in one pass, then replay each primitive's quad
     slice in order. The launches serialize on the default stream (preserving
     ROP order), so a single sync at the end suffices. */
  std::vector<uint32_t> quad_base;
  std::vector<uint32_t> quad_count;
  gpu_usc_->reset_gfx_kernel_timer();
  gpu_usc_->launch_gfx_rasterize_all(prim_count, dtype, 0, pos_base,
                                     gfx_state_.VisS_base, gfxstate_addr_,
                                     quad_base, quad_count);
  uint64_t raster_ns = gpu_usc_->gfx_kernel_ns();

  uint64_t fs_entry = fragment_shader_->get_entry();
  uint64_t quad_info_base = gpu_usc_->gfx_quad_info_base();
  uint64_t info_stride = sizeof(GfxFSInfo);
  bool opaque = gfx_state_.depth_test_enable && !gfx_state_.blend_enable;
  uint64_t packed_base = gpu_usc_->gfx_packed_fb_base();
  uint64_t fs_ns = 0;
  /* Both paths render into the packed framebuffer; pack first so any
     clear/upload to color/zs is reflected. */
  sync_packed_from_fb();
  if (opaque) {
    /* Order-independent: every primitive's quads run in a single launch and the
       ROP resolves overlap with a 64-bit atomicMin into the packed buffer. */
    uint64_t total_quads = 0;
    for (uint64_t prim_id = 0; prim_id < prim_count; prim_id++) {
      total_quads += quad_count[prim_id];
    }
    gpu_usc_->reset_gfx_kernel_timer();
    if (aot_) {
      gpu_usc_->launch_gfx_fs_batch_aot(fs_ptx_, fs_entry, quad_info_base,
                                        static_cast<uint32_t>(total_quads),
                                        packed_base, /*atomic=*/true);
    } else {
      gpu_usc_->launch_gfx_fs_batch(fs_entry, quad_info_base,
                                    static_cast<uint32_t>(total_quads),
                                    packed_base, /*atomic=*/true);
    }
    gpu_usc_->device_synchronize();
    fs_ns = gpu_usc_->gfx_kernel_ns();
  } else {
    /* Blend / no depth test: ROP order matters, so the per-primitive serialized
       launches do a non-atomic depth-test/blend RMW into the packed buffer.
       Blend reads see prior opaque results, which already live there. */
    gpu_usc_->reset_gfx_kernel_timer();
    for (uint64_t prim_id = 0; prim_id < prim_count; prim_id++) {
      if (quad_count[prim_id] == 0) {
        continue;
      }
      uint64_t info_base =
          quad_info_base +
          static_cast<uint64_t>(quad_base[prim_id]) * info_stride;
      if (aot_) {
        gpu_usc_->launch_gfx_fs_batch_aot(fs_ptx_, fs_entry, info_base,
                                          quad_count[prim_id], packed_base,
                                          /*atomic=*/false);
      } else {
        gpu_usc_->launch_gfx_fs_batch(fs_entry, info_base, quad_count[prim_id],
                                      packed_base, /*atomic=*/false);
      }
    }
    gpu_usc_->device_synchronize();
    fs_ns = gpu_usc_->gfx_kernel_ns();
  }
  /* The packed buffer is now the freshest framebuffer; color/zs are stale until
     a readback resolves them. */
  packed_dirty_ = true;
  fb_dirty_ = false;

  if (bench_) {
    fmt::print("vs_time:{}\n", vs_ns);
    fmt::print("binning_time:{}\n", binning_ns);
    fmt::print("raster_time:{}\n", raster_ns);
    fmt::print("fs_time:{}\n", fs_ns);
  }
}
#endif

int GfxEmu::write_mem(uint64_t addr, size_t size, const uint8_t *buf) {
#ifdef SIMTSIM_CUDA
  if (cuda_full_) {
    /* VRAM is authoritative; copy the exact range straight to device memory. A
       write into the framebuffer (clear/upload) makes color/zs the newest copy;
       first resolve any pending packed result so unwritten pixels survive. */
    if (overlaps_framebuffer(addr, size)) {
      sync_fb_from_packed();
      fb_dirty_ = true;
    }
    gpu_usc_->load_mem(buf, size, addr);
    return 0;
  }
#endif
  store_to_mem(this, addr, size, buf);
  return 0;
}

int GfxEmu::read_mem(uint8_t *buf, uint64_t addr, size_t size) {
#ifdef SIMTSIM_CUDA
  if (cuda_full_) {
    /* Pull only the requested range back from device memory. Resolve the packed
       buffer into color/zs first so a framebuffer readback sees the latest
       opaque results. */
    if (overlaps_framebuffer(addr, size)) {
      sync_fb_from_packed();
    }
    gpu_usc_->unload_mem(buf, size, addr);
    return 0;
  }
#endif
  for (size_t i = 0; i < size; i++) {
    buf[i] = lbu(addr + i);
  }
  return 0;
}

void GfxEmu::DrawArrays(DrawType draw_type, uint64_t indices_count) {
#ifdef SIMTSIM_CUDA
  if (cuda_full_) {
    draw_arrays_cuda_full(draw_type, indices_count);
    return;
  }
#endif
  load_shader(this, vertex_shader_);
  uint64_t num_workgroups =
      (indices_count + kVertexWorkgroupSize - 1) / kVertexWorkgroupSize;
  uint64_t vs_ns = 0;
#ifdef SIMTSIM_CUDA
  if (cuda_vs_) {
    /* VS runs on the GPU; measure kernel-only time, excluding the VRAM
       round-trip inside dispatch_vs_cuda. */
    gpu_usc_->reset_gfx_kernel_timer();
    dispatch_vs_cuda(num_workgroups, indices_count);
    vs_ns = gpu_usc_->gfx_kernel_ns();
  } else
#endif
  {
    auto vs_t0 = std::chrono::high_resolution_clock::now();
    if (mt2_ && num_workgroups > 0) {
      uint64_t num_batches =
          std::min<uint64_t>(num_workgroups, vs_usc_arr_.size());
      uint64_t workgroups_per_batch =
          (num_workgroups + num_batches - 1) / num_batches;
      std::vector<std::future<void>> futures;
      futures.reserve(num_batches);
      for (uint64_t i = 0; i < num_batches; i++) {
        uint64_t first_workgroup = i * workgroups_per_batch;
        uint64_t batch_workgroups =
            std::min(workgroups_per_batch, num_workgroups - first_workgroup);
        futures.emplace_back(vs_thread_pool_->submit_task([=, this]() {
          launch_vs_workgroups(i, first_workgroup, batch_workgroups,
                               indices_count);
        }));
      }
      for (auto &future : futures) {
        future.get();
      }
    } else {
      launch_vs_workgroups(0, 0, num_workgroups, indices_count);
    }
    auto vs_t1 = std::chrono::high_resolution_clock::now();
    vs_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(vs_t1 - vs_t0)
                .count();
  }

  int prim_count = indices_count / 3;
  bin_raster_->setup(draw_type, 0, gfx_state_.varying_slot_pos[0].base,
                     gfx_state_.VisS_base, gfx_state_.cull_face,
                     gfx_state_.front_ccw != 0);
  auto bin_t0 = std::chrono::high_resolution_clock::now();
  bin_raster_->launch_binning(prim_count);
  auto bin_t1 = std::chrono::high_resolution_clock::now();
  uint64_t binning_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(bin_t1 - bin_t0)
          .count();

  load_shader(this, fragment_shader_);
  /* FS runs quads serially through one USCSim, so it can reuse VS slice 0's
     region (VS is finished by now); one slice top is enough. */
  pix_raster_->setup(draw_type, 0, gfx_state_.varying_slot_pos[0].base,
                     gfx_state_.VisS_base, gfxstate_addr_,
                     stack_base_ + kGfxVsWgStackBytes);
  render_output_->setup(internal_fb_base_, gfx_state_.depth_test_enable != 0,
                        gfx_state_.blend_enable != 0);
#ifdef SIMTSIM_CUDA
  if (cuda_vsfs_) {
    /* Push the fragment shader code, GfxState, vertex-shader outputs and
       textures to VRAM before running fragment quads on the GPU. */
    to_device(0, mem_size_);
    gpu_usc_->reset_gfx_kernel_timer();
  }
#endif
  /* The fragment-side total spans fixed-function rasterization plus the
     per-quad shader dispatch; pix_raster_ tracks the shader portion so we can
     split them. 640x480 divided into 32x32 tiles. */
  pix_raster_->reset_shader_timer();
  auto frag_elapsed = std::chrono::nanoseconds::zero();
  for (int bin = 0; bin < 20 * 15; bin++) {
    load_internal_fb(bin);
#ifdef SIMTSIM_CUDA
    if (cuda_vsfs_) {
      to_device(internal_fb_base_, kInternalFbBytes);
    }
#endif
    fs_usc_->reset_wid_base();
    auto fs_t0 = std::chrono::high_resolution_clock::now();
    pix_raster_->launch_rasterize(prim_count, bin, fs_info_base_,
                                  fragment_shader_->get_entry());
    auto fs_t1 = std::chrono::high_resolution_clock::now();
    frag_elapsed +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(fs_t1 - fs_t0);
#ifdef SIMTSIM_CUDA
    if (cuda_vsfs_) {
      from_device(internal_fb_base_, kInternalFbBytes);
    }
#endif
    store_internal_fb(bin);
  }

  /* Split the fragment-side total: shader (per-quad dispatch) vs the
     fixed-function raster remainder. Under cuda_vsfs the shader runs on the
     GPU, so report its kernel time; otherwise the CPU interpreter time. */
  uint64_t shader_ns = pix_raster_->shader_ns();
  uint64_t raster_ns = frag_elapsed.count() - shader_ns;
  uint64_t fs_ns = shader_ns;
#ifdef SIMTSIM_CUDA
  if (cuda_vsfs_) {
    fs_ns = gpu_usc_->gfx_kernel_ns();
  }
#endif

  if (bench_) {
    fmt::print("vs_time:{}\n", vs_ns);
    fmt::print("binning_time:{}\n", binning_ns);
    fmt::print("raster_time:{}\n", raster_ns);
    fmt::print("fs_time:{}\n", fs_ns);
  }
}

int64_t GfxEmu::ld(uint64_t addr) {
  return *reinterpret_cast<int64_t *>(&mem_[addr]);
}
int64_t GfxEmu::lw(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&mem_[addr]));
}
int64_t GfxEmu::lh(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&mem_[addr]));
}
int64_t GfxEmu::lb(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&mem_[addr]));
}
uint64_t GfxEmu::lwu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&mem_[addr]));
}
uint64_t GfxEmu::lhu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&mem_[addr]));
}
uint64_t GfxEmu::lbu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&mem_[addr]));
}

void GfxEmu::sd(uint64_t addr, uint64_t value) {
  *reinterpret_cast<uint64_t *>(&mem_[addr]) = value;
}
void GfxEmu::sw(uint64_t addr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(&mem_[addr]) = value;
}
void GfxEmu::sh(uint64_t addr, uint16_t value) {
  *reinterpret_cast<uint16_t *>(&mem_[addr]) = value;
}
void GfxEmu::sb(uint64_t addr, uint8_t value) {
  *reinterpret_cast<uint8_t *>(&mem_[addr]) = value;
}
/* TODO: This indirection is unnecessary, I can just connect the coponents */
void GfxEmu::rop_submit(uint32_t pos, uint32_t depth, uint32_t color) {
  render_output_->submit(pos, depth, color);
}
uint32_t GfxEmu::tex_sample(uint8_t tex_idx, uint32_t u, uint32_t v,
                            uint32_t lod) {
  return texture_unit_->tex_sample(tex_idx, u, v, lod);
}

}  // namespace gfx
