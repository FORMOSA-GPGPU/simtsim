#ifndef SIMTSIM_CPU_AOT_H
#define SIMTSIM_CPU_AOT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SimtsimAotDispatch SimtsimAotDispatch;

typedef enum {
  SIMTSIM_AOT_FETCH,
  SIMTSIM_AOT_LOAD,
  SIMTSIM_AOT_STORE,
  SIMTSIM_AOT_ATOMIC
} SimtsimAotAccess;

/* Return nonzero if the entire physical guest range permits the access.
 * ATOMIC requires both read and write permission. The engine checks backing
 * bounds and natural alignment independently. */
typedef int (*SimtsimAotValidate)(void *user, uint64_t addr, uint32_t width,
                                  SimtsimAotAccess access);

typedef struct {
  uint64_t mcause, mepc, mtval;
} SimtsimAotTrap;

typedef struct {
  uint64_t translated_blocks, native_block_calls, translation_ns;
} SimtsimAotStats;

/* One handle per kernel dispatch. Backing must be eight-byte aligned.
 * Code bytes and permissions must remain stable for this dispatch.
 * The caller owns backing and user until destroy. Work-groups on this handle
 * run sequentially and share code.
 * A null validator permits all in-bounds addresses. */
SimtsimAotDispatch *simtsim_aot_create(uint8_t *backing, uint64_t size,
                                       SimtsimAotValidate validate, void *user);
/* A sequential device worker can share its own issue clock across dispatches.
 * Initialize *device_cycle on cold boot. It must outlive the handle, and only
 * one work-group may use that clock at a time. Passing NULL gives the dispatch
 * a private clock starting at zero, as with simtsim_aot_create. */
SimtsimAotDispatch *simtsim_aot_create_with_clock(uint8_t *backing,
                                                  uint64_t size,
                                                  SimtsimAotValidate validate,
                                                  void *user,
                                                  uint64_t *device_cycle);
void simtsim_aot_destroy(SimtsimAotDispatch *dispatch);

/* threads is the logical work-group size (1 to 64). The SM starts every lane
 * of each allocated four-lane warp at entry_pc, with consecutive mhartid
 * values starting at zero. Guest startup uses WGInfo.num_threads to retire
 * padding lanes before they enter the kernel body.
 * Zero stack_bytes_per_thread disables remapping. Otherwise the SM interleaves
 * eight-byte elements across all 64 private stacks, even in partial groups.
 * The per-thread stack size must be a power of two of at least eight bytes.
 * Align stack_base to the full 64-stack region size. Returns 0 on ECALL, 1 on
 * a guest trap, and -1 on an invalid argument, engine error, or work-group
 * barrier deadlock caused by an already-exited warp. */
int simtsim_aot_run_workgroup(SimtsimAotDispatch *dispatch, uint64_t entry_pc,
                              uint64_t wginfo, uint32_t threads,
                              uint64_t stack_base,
                              uint32_t stack_bytes_per_thread,
                              SimtsimAotTrap *trap);
SimtsimAotStats simtsim_aot_stats(const SimtsimAotDispatch *dispatch);

#ifdef __cplusplus
}
#endif
#endif
