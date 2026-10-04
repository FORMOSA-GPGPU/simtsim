#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "BS_thread_pool.hpp"
#include "bin_raster_sim.h"
#include "gfx/types.h"
#include "if_mem.h"
#include "pix_raster_sim.h"
#include "program.h"
#include "render_output_sim.h"
#include "rsp_stub.h"
#include "sim_device.h"
#include "texture_sim.h"
#include "uscsim.h"

class USCSimCU;

namespace gfx {
class GfxEmu : public IF_MEM, public IF_ROP, public IF_TEX {
 public:
  explicit GfxEmu(size_t mem_size, SimDeviceConfig config);
  ~GfxEmu();
  void setup(Program *vs, Program *fs, GfxState *gfx_state,
             uint64_t gfxstate_addr, uint64_t vs_info_base,
             uint64_t fs_info_base, uint64_t color_base, uint64_t zs_base,
             uint64_t internal_fb_base, uint64_t stack_base);
  /* Non-indexed draw */
  void DrawArrays(DrawType draw_type, uint64_t indices_count);

  int64_t ld(uint64_t addr) override;
  int64_t lw(uint64_t addr) override;
  int64_t lh(uint64_t addr) override;
  int64_t lb(uint64_t addr) override;
  uint64_t lwu(uint64_t addr) override;
  uint64_t lhu(uint64_t addr) override;
  uint64_t lbu(uint64_t addr) override;

  void sd(uint64_t addr, uint64_t value) override;
  void sw(uint64_t addr, uint32_t value) override;
  void sh(uint64_t addr, uint16_t value) override;
  void sb(uint64_t addr, uint8_t value) override;
  void rop_submit(uint32_t pos, uint32_t depth, uint32_t color) override;
  uint32_t tex_sample(uint8_t tex_idx, uint32_t u, uint32_t v,
                      uint32_t lod) override;
  /* Driver-facing memory access. cuda_full is authoritative in VRAM (copies
     the exact range each way); other modes use host memory. */
  int write_mem(uint64_t addr, size_t size, const uint8_t *buf);
  int read_mem(uint8_t *buf, uint64_t addr, size_t size);

 private:
  void launch_vs_workgroups(size_t usc_id, uint64_t first_workgroup,
                            uint64_t num_workgroups, uint64_t indices_count);
  void load_internal_fb(int bin_id);
  void store_internal_fb(int bin_id);
#ifdef SIMTSIM_CUDA
  /* Copy a memory range between host mem_ and GPU VRAM */
  void to_device(uint64_t addr, size_t size);
  void from_device(uint64_t addr, size_t size);
  /* keep_on_device leaves the VS output in VRAM for the GPU pipeline; otherwise
     it is read back for the CPU fixed-function stages. */
  void dispatch_vs_cuda(uint64_t num_workgroups, uint64_t indices_count,
                        bool keep_on_device = false);
  /* Push a shader's PT_LOAD segments from host mem_ into VRAM */
  void shader_to_device(Program *shader);
  /* Full GPU pipeline with data resident in VRAM (cuda_full mode). */
  void draw_arrays_cuda_full(DrawType draw_type, uint64_t indices_count);
  /* Lazy coherence between the canonical color/zs buffers and the persistent
     packed depth|color buffer used by the one-launch opaque path. pack runs
     only when color/zs is newer (fb_dirty_); resolve only when packed is newer
     (packed_dirty_). */
  void sync_packed_from_fb();
  void sync_fb_from_packed();
  /* True if the byte range [addr, addr+size) overlaps the color or zs buffers.
   */
  bool overlaps_framebuffer(uint64_t addr, size_t size) const;
#endif
  /* Components */
  std::unique_ptr<uint8_t[]> mem_;
  size_t mem_size_;
  std::unique_ptr<USCSim> vs_usc_;
  std::vector<USCSim> vs_usc_arr_;
  std::unique_ptr<BS::thread_pool<>> vs_thread_pool_;
  std::unique_ptr<USCSim> fs_usc_;
  std::unique_ptr<BinRasterSim> bin_raster_;
  std::unique_ptr<PixRasterSim> pix_raster_;
  std::unique_ptr<RenderOutputSim> render_output_;
  std::unique_ptr<TextureSim> texture_unit_;
  std::unique_ptr<RSPStub> rsp_stub_;

  /* Software state */
  Program *vertex_shader_;
  Program *fragment_shader_;
  GfxState gfx_state_;
  uint64_t gfxstate_addr_;
  uint64_t vs_info_base_;
  uint64_t fs_info_base_;
  uint64_t color_base_;
  uint64_t zs_base_;
  uint64_t internal_fb_base_;
  /* Driver-allocated shader stack region; each VS batch takes a disjoint
     slice so concurrent (mt2) workgroups never share stack memory. */
  uint64_t stack_base_;

  bool ct_;
  bool aot_;
  bool bench_;
  bool mt2_;
#ifdef SIMTSIM_CUDA
  bool cuda_vs_;
  bool cuda_vsfs_;
  bool cuda_full_;
  bool binblk_;
  /* color/zs newer than the packed buffer (init true so the first opaque draw
     packs the cleared framebuffer). */
  bool fb_dirty_ = true;
  /* packed buffer newer than color/zs (set after a one-launch opaque draw). */
  bool packed_dirty_ = false;
  std::unique_ptr<USCSimCU> gpu_usc_;
  /* Translated shader PTX for the AOT graphics path, cached in setup(). */
  std::string vs_ptx_;
  std::string fs_ptx_;
#endif
};
}  // namespace gfx
