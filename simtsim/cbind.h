#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "core/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SimDevice SimtsimSystem;
typedef struct SimtsimProgram SimtsimProgram;

typedef struct {
  bool debug;
  bool mt;
  bool mt2;
  bool simd;
  bool ct;
  bool aot;
  bool cuda;
  bool cuda_vs;
  bool cuda_vsfs;
  bool cuda_full;
  bool binblk;
  bool bench;
  bool sremap;
  int num_threads;
  int maxreg;
  const char *ptx_file;
} SimtsimConfig;

SimtsimSystem *simtsim_create(uint64_t mem_size, SimtsimConfig config);
SimtsimConfig simtsim_get_config(SimtsimSystem *usys);
SimtsimProgram *simtsim_create_program(const char *file, int ct, int aot,
                                       int aot_simd, int cuda, int bench,
                                       int sremap, int gfx);
int simtsim_launch_kernel(SimtsimSystem *usys, SimtsimProgram *kernel,
                          const char *kernel_name, Dim3 global_size,
                          Dim3 local_size);
int simtsim_launch_kernel_mt(SimtsimSystem *usys, SimtsimProgram *kernel,
                             const char *kernel_name, Dim3 global_size,
                             Dim3 local_size);
int simtsim_launch_kernel_cu(SimtsimSystem *usys, SimtsimProgram *kernel,
                             const char *kernel_name, Dim3 global_size,
                             Dim3 local_size);
void simtsim_program_print_ct_cache(SimtsimProgram *kernel);
void simtsim_program_print_aot_opt_module(SimtsimProgram *kernel);
void simtsim_program_print_aot_unopt_module(SimtsimProgram *kernel);
void simtsim_program_print_aot_opt_asm(SimtsimProgram *kernel);
int simtsim_launch_vs(SimtsimSystem *usys, SimtsimProgram *kernel,
                      uint32_t wg_size);
typedef enum {
  SIMTSIM_PTR_INFO,
  SIMTSIM_PTR_ARG,
  SIMTSIM_PTR_STATE,
  SIMTSIM_PTR_STACK_BASE,
  SIMTSIM_PTR_STACK_SIZE,
  SIMTSIM_PTR_LOCAL_MEM_BASE,
  SIMTSIM_PTR_LOCAL_MEM_SIZE,
} SimtsimPtrType;

void simtsim_set_pointer(SimtsimSystem *usys, SimtsimPtrType ptr,
                         uint64_t value);
void simtsim_destroy(SimtsimSystem *usys);
void simtsim_program_destroy(SimtsimProgram *ukern);
int simtsim_read_mem(SimtsimSystem *usys, uint8_t *buf, uint64_t addr,
                     size_t size);
int simtsim_write_mem(SimtsimSystem *usys, uint64_t addr, size_t size,
                      uint8_t *buf);

typedef struct BinRasterTester BinRasterTester;
typedef struct PixRasterTester PixRasterTester;
typedef struct RenderOutputTester RenderOutputTester;
typedef struct TextureTester TextureTester;
typedef struct GfxEmu GfxEmu;
/* Mirror of util.h:gfx::GfxLayout */
typedef struct {
  uint64_t base;
  uint64_t stride;
} GfxLayout;

typedef enum {
  GFX_TEX_RGBA8,
} GfxTexFormat;

typedef enum {
  GFX_FILTER_NEAREST,
  GFX_FILTER_LINEAR,
} GfxTexFilter;

typedef enum {
  GFX_WRAP_REPEAT,
  GFX_WRAP_CLAMP_TO_EDGE,
  GFX_WRAP_CLAMP_TO_BORDER,
  GFX_WRAP_MIRRORED_REPEAT,
  GFX_WRAP_MIRROR_CLAMP_TO_EDGE,
} GfxTexWrap;

typedef enum {
  GFX_CULL_NONE,
  GFX_CULL_FRONT,
  GFX_CULL_BACK,
  GFX_CULL_FRONT_AND_BACK,
} GfxCullFace;

typedef struct {
  uint64_t base;
  uint32_t width;
  uint32_t height;
  GfxTexFormat format;
  GfxTexFilter min_filter;
  GfxTexFilter mag_filter;
  GfxTexWrap wrap_u;
  GfxTexWrap wrap_v;
} TexState;

/* Mirror of util.h:gfx::GfxState */
typedef struct {
  GfxLayout vert_attrib_generic[16];
  GfxLayout varying_slot_pos[1];
  GfxLayout varying_slot_psize[1];
  GfxLayout varying_slot_var[32];
  GfxLayout frag_result_data[8];
  TexState tex_state[8];
  float viewport_scale[3];
  float viewport_offset[3];
  uint64_t ubo_base[16];
  uint64_t VisS_base;
  GfxCullFace cull_face;
  uint32_t front_ccw;
  uint32_t depth_test_enable;
  uint32_t blend_enable;
} GfxState;

BinRasterTester *gfxemu_bin_raster_create(uint64_t mem_size);
void gfxemu_bin_raster_setup(BinRasterTester *tester, int draw_type,
                             uint64_t index_base, uint64_t pos_base,
                             uint64_t viss_base);
void gfxemu_bin_raster_launch_binning(BinRasterTester *tester,
                                      uint64_t prim_count);
void gfxemu_bin_raster_destroy(BinRasterTester *tester);

PixRasterTester *gfxemu_pix_raster_create(uint64_t mem_size);
void gfxemu_pix_raster_setup(PixRasterTester *tester, int draw_type,
                             uint64_t index_base, uint64_t pos_base,
                             uint64_t viss_base, uint64_t gfxtate_addr);
void gfxemu_pix_raster_launch_rasterize(PixRasterTester *tester,
                                        uint64_t prim_count, uint64_t bin_id,
                                        uint64_t info_addr, uint64_t fs_entry);
void gfxemu_pix_raster_destroy(PixRasterTester *tester);

RenderOutputTester *gfxemu_render_output_create(uint64_t mem_size);
void gfxemu_render_output_rop_setup(RenderOutputTester *tester,
                                    uint64_t fb_base);
void gfxemu_render_output_rop_submit(RenderOutputTester *tester, uint32_t pos,
                                     float depth, uint32_t color);
void gfxemu_render_output_destroy(RenderOutputTester *tester);

int gfxemu_read_mem(void *tester, uint8_t *buf, uint64_t addr, size_t size);
int gfxemu_write_mem(void *tester, uint64_t addr, size_t size, uint8_t *buf);

GfxEmu *gfxemu_create(uint64_t mem_size, SimtsimConfig config);
void gfxemu_setup(GfxEmu *gfxemu, SimtsimProgram *vs, SimtsimProgram *fs,
                  GfxState *gfx_state, uint64_t gfxstate_addr,
                  uint64_t vs_info_base, uint64_t fs_info_base,
                  uint64_t color_base, uint64_t zs_base,
                  uint64_t internal_fb_base, uint64_t stack_base);
void gfxemu_draw_arrays(GfxEmu *gfxemu, int draw_type, uint64_t indices_count);
void gfxemu_destroy(GfxEmu *gfxemu);

TextureTester *gfxemu_texture_unit_create(uint64_t mem_size);
void gfxemu_texture_unit_setup(TextureTester *tester, uint8_t idx,
                               const TexState *tex_state);
uint32_t gfxemu_texture_sample(TextureTester *tester, uint8_t tex_idx, float u,
                               float v, float lod);
void gfxemu_texture_unit_destroy(TextureTester *tester);

#ifdef __cplusplus
}
#endif
