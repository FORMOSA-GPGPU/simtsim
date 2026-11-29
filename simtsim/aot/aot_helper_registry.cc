#include "aot_helper_registry.h"

#include <cstdint>
#include <utility>

#include "aot_softfloat_helper.h"
#include "llvm/ExecutionEngine/Orc/AbsoluteSymbols.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/Error.h"

class Warp;

extern "C" uint64_t aot_remap_addr(Warp *w, uint64_t addr);
extern "C" uint8_t *aot_checked_address(Warp *w, uint32_t lane, uint64_t addr,
                                        uint32_t width, uint32_t access);
extern "C" void aot_gfx_rop(Warp *w, uint32_t pos, uint32_t depth,
                            uint32_t color);
extern "C" uint32_t aot_gfx_tex(Warp *w, uint8_t tex_id, uint32_t u, uint32_t v,
                                uint32_t lod);

#ifdef SIMTSIM_TRACE
extern "C" void aot_trace_instr(Warp *w, int cls);
extern "C" void aot_trace_mem(Warp *w, uint64_t a0, uint64_t a1, uint64_t a2,
                              uint64_t a3);
extern "C" void aot_simd_trace_instr(Warp *w, int cls, uint64_t amask);
extern "C" void aot_simd_trace_mem(Warp *w, uint64_t amask,
                                   const uint64_t *addrs);
#endif

void register_aot_helpers(llvm::orc::LLJIT &jit) {
  llvm::orc::MangleAndInterner mangle(jit.getExecutionSession(),
                                      jit.getDataLayout());
  llvm::orc::SymbolMap symbols;

#define REGISTER_AOT_HELPER(name) \
  symbols[mangle(#name)] = llvm::orc::ExecutorSymbolDef::fromPtr(&name)

#define REGISTER_NON_RNE_HELPERS(name)       \
  REGISTER_AOT_HELPER(__riscv_##name##_rtz); \
  REGISTER_AOT_HELPER(__riscv_##name##_rdn); \
  REGISTER_AOT_HELPER(__riscv_##name##_rup); \
  REGISTER_AOT_HELPER(__riscv_##name##_rmm)

#define REGISTER_ALL_RM_HELPERS(name)        \
  REGISTER_AOT_HELPER(__riscv_##name##_rne); \
  REGISTER_NON_RNE_HELPERS(name)

  REGISTER_NON_RNE_HELPERS(fadd_s);
  REGISTER_NON_RNE_HELPERS(fsub_s);
  REGISTER_NON_RNE_HELPERS(fmul_s);
  REGISTER_NON_RNE_HELPERS(fdiv_s);
  REGISTER_NON_RNE_HELPERS(fsqrt_s);
  REGISTER_NON_RNE_HELPERS(fmadd_s);
  REGISTER_NON_RNE_HELPERS(fmsub_s);
  REGISTER_NON_RNE_HELPERS(fnmadd_s);
  REGISTER_NON_RNE_HELPERS(fnmsub_s);

  REGISTER_NON_RNE_HELPERS(fadd_d);
  REGISTER_NON_RNE_HELPERS(fsub_d);
  REGISTER_NON_RNE_HELPERS(fmul_d);
  REGISTER_NON_RNE_HELPERS(fdiv_d);
  REGISTER_NON_RNE_HELPERS(fsqrt_d);
  REGISTER_NON_RNE_HELPERS(fmadd_d);
  REGISTER_NON_RNE_HELPERS(fmsub_d);
  REGISTER_NON_RNE_HELPERS(fnmadd_d);
  REGISTER_NON_RNE_HELPERS(fnmsub_d);

  REGISTER_ALL_RM_HELPERS(fcvt_w_s);
  REGISTER_ALL_RM_HELPERS(fcvt_wu_s);
  REGISTER_ALL_RM_HELPERS(fcvt_l_s);
  REGISTER_ALL_RM_HELPERS(fcvt_lu_s);
  REGISTER_ALL_RM_HELPERS(fcvt_s_w);
  REGISTER_ALL_RM_HELPERS(fcvt_s_wu);
  REGISTER_ALL_RM_HELPERS(fcvt_s_l);
  REGISTER_ALL_RM_HELPERS(fcvt_s_lu);
  REGISTER_ALL_RM_HELPERS(fcvt_w_d);
  REGISTER_ALL_RM_HELPERS(fcvt_wu_d);
  REGISTER_ALL_RM_HELPERS(fcvt_l_d);
  REGISTER_ALL_RM_HELPERS(fcvt_lu_d);
  REGISTER_ALL_RM_HELPERS(fcvt_s_d);
  REGISTER_ALL_RM_HELPERS(fcvt_d_l);
  REGISTER_ALL_RM_HELPERS(fcvt_d_lu);

  REGISTER_AOT_HELPER(aot_remap_addr);
  REGISTER_AOT_HELPER(aot_checked_address);
  for (const auto &helper : loaded_fp_helpers()) {
    symbols[mangle(helper.name)] =
        llvm::orc::ExecutorSymbolDef::fromPtr(helper.execute);
  }
  REGISTER_AOT_HELPER(aot_gfx_rop);
  REGISTER_AOT_HELPER(aot_gfx_tex);

#ifdef SIMTSIM_TRACE
  REGISTER_AOT_HELPER(aot_trace_instr);
  REGISTER_AOT_HELPER(aot_trace_mem);
  REGISTER_AOT_HELPER(aot_simd_trace_instr);
  REGISTER_AOT_HELPER(aot_simd_trace_mem);
#endif

#undef REGISTER_ALL_RM_HELPERS
#undef REGISTER_NON_RNE_HELPERS
#undef REGISTER_AOT_HELPER

  llvm::cantFail(jit.getMainJITDylib().define(
      llvm::orc::absoluteSymbols(std::move(symbols))));
}
