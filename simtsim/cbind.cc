#include "cbind.h"

#include <bit>

#include "bin_raster_tester.h"
#include "gfxemu.h"
#include "pix_raster_tester.h"
#include "program.h"
#include "render_output_tester.h"
#include "sim_device.h"
#include "texture_tester.h"

extern "C" SimtsimSystem *simtsim_create(uint64_t mem_size,
                                         SimtsimConfig config) {
  SimDeviceConfig dev_config;
  dev_config.debug = config.debug;
  dev_config.mt = config.mt;
  dev_config.mt2 = config.mt2;
  dev_config.simd = config.simd;
  dev_config.ct = config.ct;
  dev_config.aot = config.aot;
  dev_config.cuda = config.cuda;
  dev_config.cuda_vs = config.cuda_vs;
  dev_config.cuda_vsfs = config.cuda_vsfs;
  dev_config.cuda_full = config.cuda_full;
  dev_config.binblk = config.binblk;
  dev_config.bench = config.bench;
  dev_config.sremap = config.sremap;
  dev_config.num_threads = config.num_threads;
  dev_config.maxreg = config.maxreg;
  if (config.ptx_file) dev_config.ptx_file = config.ptx_file;
  return reinterpret_cast<SimtsimSystem *>(new SimDevice(mem_size, dev_config));
}

extern "C" SimtsimConfig simtsim_get_config(SimtsimSystem *usys) {
  const SimDeviceConfig &dev_config =
      reinterpret_cast<SimDevice *>(usys)->config_;
  SimtsimConfig config;
  config.debug = dev_config.debug;
  config.mt = dev_config.mt;
  config.mt2 = dev_config.mt2;
  config.simd = dev_config.simd;
  config.ct = dev_config.ct;
  config.aot = dev_config.aot;
  config.cuda = dev_config.cuda;
  config.cuda_vs = dev_config.cuda_vs;
  config.cuda_vsfs = dev_config.cuda_vsfs;
  config.cuda_full = dev_config.cuda_full;
  config.binblk = dev_config.binblk;
  config.bench = dev_config.bench;
  config.sremap = dev_config.sremap;
  config.num_threads = dev_config.num_threads;
  config.maxreg = dev_config.maxreg;
  config.ptx_file =
      dev_config.ptx_file.empty() ? nullptr : dev_config.ptx_file.c_str();
  return config;
}

extern "C" SimtsimProgram *simtsim_create_program(const char *file, int ct,
                                                  int aot, int aot_simd,
                                                  int cuda, int bench,
                                                  int sremap, int gfx) {
  auto *res = new Program(file, ct, aot, aot_simd, cuda, bench, sremap, gfx);
  return reinterpret_cast<SimtsimProgram *>(res);
}

extern "C" void simtsim_program_print_ct_cache(SimtsimProgram *program) {
  reinterpret_cast<Program *>(program)->print_ct_cache();
}

extern "C" void simtsim_program_print_aot_opt_module(SimtsimProgram *program) {
  reinterpret_cast<Program *>(program)->print_opt_aot_module();
}

extern "C" void simtsim_program_print_aot_unopt_module(
    SimtsimProgram *program) {
  reinterpret_cast<Program *>(program)->print_unopt_aot_module();
}

extern "C" void simtsim_program_print_aot_opt_asm(SimtsimProgram *program) {
  reinterpret_cast<Program *>(program)->print_opt_aot_asm();
}

extern "C" int simtsim_launch_vs(SimtsimSystem *usys, SimtsimProgram *program,
                                 uint32_t wg_size) {
  return reinterpret_cast<SimDevice *>(usys)->launch_vs(
      reinterpret_cast<Program *>(program), wg_size);
}

extern "C" int simtsim_launch_kernel(SimtsimSystem *usys,
                                     SimtsimProgram *program,
                                     const char *kernel_name, Dim3 global_size,
                                     Dim3 local_size) {
  return reinterpret_cast<SimDevice *>(usys)->launch_kernel(
      reinterpret_cast<Program *>(program), kernel_name, global_size,
      local_size);
}

extern "C" int simtsim_launch_kernel_mt(SimtsimSystem *usys,
                                        SimtsimProgram *program,
                                        const char *kernel_name,
                                        Dim3 global_size, Dim3 local_size) {
  return reinterpret_cast<SimDevice *>(usys)->launch_kernel_mt(
      reinterpret_cast<Program *>(program), kernel_name, global_size,
      local_size);
}

#ifdef SIMTSIM_CUDA
extern "C" int simtsim_launch_kernel_cu(SimtsimSystem *usys,
                                        SimtsimProgram *program,
                                        const char *kernel_name,
                                        Dim3 global_size, Dim3 local_size) {
  return reinterpret_cast<SimDevice *>(usys)->launch_kernel_cu(
      reinterpret_cast<Program *>(program), kernel_name, global_size,
      local_size);
}
#endif

extern "C" void simtsim_set_pointer(SimtsimSystem *usys, SimtsimPtrType ptr,
                                    uint64_t value) {
  reinterpret_cast<SimDevice *>(usys)->set_pointer(static_cast<PtrType>(ptr),
                                                   value);
}

extern "C" void simtsim_destroy(SimtsimSystem *usys) {
  delete reinterpret_cast<SimDevice *>(usys);
}

extern "C" void simtsim_program_destroy(SimtsimProgram *ukern) {
  delete reinterpret_cast<Program *>(ukern);
}

extern "C" int simtsim_read_mem(SimtsimSystem *usys, uint8_t *buf,
                                uint64_t addr, size_t size) {
  return reinterpret_cast<SimDevice *>(usys)->read_mem(buf, addr, size);
}

extern "C" int simtsim_write_mem(SimtsimSystem *usys, uint64_t addr,
                                 size_t size, uint8_t *buf) {
  return reinterpret_cast<SimDevice *>(usys)->write_mem(addr, size, buf);
}

extern "C" BinRasterTester *gfxemu_bin_raster_create(uint64_t mem_size) {
  return new BinRasterTester(mem_size);
}

extern "C" void gfxemu_bin_raster_setup(BinRasterTester *tester, int draw_type,
                                        uint64_t index_base, uint64_t pos_base,
                                        uint64_t viss_base) {
  tester->bin_raster_sim_->setup(static_cast<gfx::DrawType>(draw_type),
                                 index_base, pos_base, viss_base,
                                 gfx::GfxCullFace::NONE, false);
}

extern "C" void gfxemu_bin_raster_launch_binning(BinRasterTester *tester,
                                                 uint64_t prim_count) {
  tester->bin_raster_sim_->launch_binning(prim_count);
}

void gfxemu_bin_raster_destroy(BinRasterTester *tester) { delete tester; }

extern "C" PixRasterTester *gfxemu_pix_raster_create(uint64_t mem_size) {
  return new PixRasterTester(mem_size);
}

extern "C" void gfxemu_pix_raster_setup(PixRasterTester *tester, int draw_type,
                                        uint64_t index_base, uint64_t pos_base,
                                        uint64_t viss_base,
                                        uint64_t gfxtate_addr) {
  /* Tester only extracts the pixmask; it never runs a shader, so the
     fragment stack base is unused. */
  tester->pix_raster_sim_->setup(static_cast<gfx::DrawType>(draw_type),
                                 index_base, pos_base, viss_base, gfxtate_addr,
                                 0);
}

extern "C" void gfxemu_pix_raster_launch_rasterize(PixRasterTester *tester,
                                                   uint64_t prim_count,
                                                   uint64_t bin_id,
                                                   uint64_t info_addr,
                                                   uint64_t fs_entry) {
  tester->pix_raster_sim_->launch_rasterize(prim_count, bin_id, info_addr,
                                            fs_entry);
}

extern "C" void gfxemu_pix_raster_destroy(PixRasterTester *tester) {
  delete tester;
}

extern "C" RenderOutputTester *gfxemu_render_output_create(uint64_t mem_size) {
  return new RenderOutputTester(mem_size);
}

extern "C" void gfxemu_render_output_rop_setup(RenderOutputTester *tester,
                                               uint64_t fb_base) {
  tester->render_output_sim_->setup(fb_base, true, false);
}

extern "C" void gfxemu_render_output_rop_submit(RenderOutputTester *tester,
                                                uint32_t pos, float depth,
                                                uint32_t color) {
  tester->render_output_sim_->submit(pos, std::bit_cast<uint32_t>(depth),
                                     color);
}

extern "C" void gfxemu_render_output_destroy(RenderOutputTester *tester) {
  delete tester;
}

extern "C" int gfxemu_read_mem(void *tester, uint8_t *buf, uint64_t addr,
                               size_t size) {
  return reinterpret_cast<gfx::GfxEmu *>(tester)->read_mem(buf, addr, size);
}

extern "C" int gfxemu_write_mem(void *tester, uint64_t addr, size_t size,
                                uint8_t *buf) {
  return reinterpret_cast<gfx::GfxEmu *>(tester)->write_mem(addr, size, buf);
}

extern "C" GfxEmu *gfxemu_create(uint64_t mem_size, SimtsimConfig config) {
  SimDeviceConfig dev_config;
  dev_config.debug = config.debug;
  dev_config.mt = config.mt;
  dev_config.mt2 = config.mt2;
  dev_config.simd = config.simd;
  dev_config.ct = config.ct;
  dev_config.aot = config.aot;
  dev_config.cuda = config.cuda;
  dev_config.cuda_vs = config.cuda_vs;
  dev_config.cuda_vsfs = config.cuda_vsfs;
  dev_config.cuda_full = config.cuda_full;
  dev_config.binblk = config.binblk;
  dev_config.bench = config.bench;
  dev_config.sremap = config.sremap;
  dev_config.num_threads = config.num_threads;
  dev_config.maxreg = config.maxreg;
  if (config.ptx_file) dev_config.ptx_file = config.ptx_file;
  return reinterpret_cast<GfxEmu *>(new gfx::GfxEmu(mem_size, dev_config));
}

/* Ensure valid memcpy */
static_assert(sizeof(gfx::GfxState) == sizeof(GfxState));
extern "C" void gfxemu_setup(GfxEmu *gfxemu, SimtsimProgram *vs,
                             SimtsimProgram *fs, GfxState *gfxstate,
                             uint64_t gfxstate_addr, uint64_t vs_info_base,
                             uint64_t fs_info_base, uint64_t color_base,
                             uint64_t zs_base, uint64_t internal_fb_base,
                             uint64_t stack_base) {
  auto *emu = reinterpret_cast<gfx::GfxEmu *>(gfxemu);
  gfx::GfxState *state = reinterpret_cast<gfx::GfxState *>(gfxstate);
  emu->setup(reinterpret_cast<Program *>(vs), reinterpret_cast<Program *>(fs),
             state, gfxstate_addr, vs_info_base, fs_info_base, color_base,
             zs_base, internal_fb_base, stack_base);
}

extern "C" void gfxemu_draw_arrays(GfxEmu *gfxemu, int draw_type,
                                   uint64_t indices_count) {
  auto *emu = reinterpret_cast<gfx::GfxEmu *>(gfxemu);
  emu->DrawArrays(static_cast<gfx::DrawType>(draw_type), indices_count);
}

extern "C" void gfxemu_destroy(GfxEmu *gfxemu) {
  delete reinterpret_cast<gfx::GfxEmu *>(gfxemu);
}

extern "C" TextureTester *gfxemu_texture_unit_create(uint64_t mem_size) {
  return new TextureTester(mem_size);
}

extern "C" void gfxemu_texture_unit_setup(TextureTester *tester, uint8_t idx,
                                          const TexState *tex_state) {
  tester->texture_sim_->setup(
      idx, reinterpret_cast<const gfx::TexState *>(tex_state));
}

extern "C" uint32_t gfxemu_texture_sample(TextureTester *tester,
                                          uint8_t tex_idx, float u, float v,
                                          float lod) {
  return tester->texture_sim_->tex_sample(tex_idx, std::bit_cast<uint32_t>(u),
                                          std::bit_cast<uint32_t>(v),
                                          std::bit_cast<uint32_t>(lod));
}

extern "C" void gfxemu_texture_unit_destroy(TextureTester *tester) {
  delete tester;
}
