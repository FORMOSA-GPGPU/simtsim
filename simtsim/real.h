#pragma once

#include "core/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  SIMTSIM_REAL_FETCH,
  SIMTSIM_REAL_LOAD,
  SIMTSIM_REAL_STORE,
  SIMTSIM_REAL_ATOMIC
} SimtsimRealAccess;

typedef struct {
  uint8_t *backing; /* Eight-byte aligned, shared for the entire launch. */
  uint64_t size;
  /* Optional. Return nonzero if the entire physical range permits the access.
   * Atomic accesses require both read and write permission. */
  int (*validate)(void *user, uint64_t addr, uint32_t width, SimtsimRealAccess);
  void *user;
} SimtsimRealMemory;

typedef struct {
  uint64_t mcause, mepc, mtval;
} SimtsimRealTrap;

typedef struct {
  uint64_t translated_blocks, native_block_calls, translation_ns;
} SimtsimRealStats;

/* Synchronously run the already-loaded grid at entry_pc. Each group receives
 * its WGInfo at wginfo_addr. Groups reuse one local-memory slot, z fastest.
 * The SM starts all four lanes of each allocated warp (up to 64 threads).
 * remap_stack interleaves eight-byte elements across all 64 private stacks.
 * The stack size must then be a power of two >= 8, with a 64-stack aligned
 * base. device_cycle optionally carries the sequential device clock across
 * launches. Code and access permissions must stay stable during the call. stats
 * is optional. Returns 0 on success, 1 with the first guest trap after running
 * the grid, or -1 on invalid arguments or engine failure (including barrier
 * deadlock). */
int simtsim_real_launch_kernel(const SimtsimRealMemory *memory,
                               uint64_t entry_pc, uint64_t wginfo_addr,
                               const WGInfo *info, int remap_stack,
                               uint64_t *device_cycle, SimtsimRealTrap *trap,
                               SimtsimRealStats *stats);

#ifdef __cplusplus
}
#endif
