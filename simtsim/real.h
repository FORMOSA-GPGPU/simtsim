#pragma once

#include <stdbool.h>
#include <stdint.h>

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
  uint8_t *backing; /* Eight-byte aligned, borrowed for the device lifetime. */
  uint64_t size;
  /* Optional. Return nonzero if the entire physical range permits the access.
   * Atomic accesses require both read and write permission. */
  int (*validate)(void *user, uint64_t addr, uint32_t width, SimtsimRealAccess);
  void *user;
} SimtsimRealMemory;

/* Slot zero of the device's work-group, stack and local memory pools. */
typedef struct {
  uint64_t wginfo_addr, wginfo_size;
  uint64_t stack_base;
  uint32_t stack_bytes_per_thread;
  uint64_t local_mem_base, local_mem_size;
} SimtsimRealResources;

typedef struct {
  uint64_t translated_blocks, native_block_calls, translation_ns;
} SimtsimRealStats;

typedef struct SimtsimLoadedDevice SimtsimLoadedDevice;

typedef struct {
  uint64_t entry_pc;
  uint32_t work_dim;
  uint32_t num_groups[3], local_size[3], global_offset[3];
  uint64_t trampoline_pc, args_addr;
  uint32_t local_mem_bytes;
  bool remap_stack;
  uint64_t printf_buffer_addr, printf_position_addr;
  uint32_t printf_capacity;
} SimtsimKernelLaunch;

typedef struct {
  uint64_t mcause, mepc, mtval;
} SimtsimTrap;

typedef enum {
  SIMTSIM_RUN_OK,
  SIMTSIM_RUN_GUEST_TRAP,
  SIMTSIM_RUN_INVALID_GRID,
  SIMTSIM_RUN_ENGINE_ERROR
} SimtsimRunResult;

/* CPU AOT with borrowed memory. Copies both descriptors. backing and the
 * optional validator's user context must outlive the device. Each new device
 * starts with a zero issue clock. Returns NULL on invalid memory/resources or
 * allocation failure. */
SimtsimLoadedDevice *simtsim_create_loaded_device(
    const SimtsimRealMemory *memory, const SimtsimRealResources *resources);

/* Device-owned backing for CPU AOT (default) or SIMTSIM_CONFIG=aot,cuda.
 * The caller supplies executable read/write regions. Local memory is data
 * only. Regions must remain valid and immutable until device destruction.
 * On success *backing is host accessible until device destruction. */
#define SIMTSIM_REAL_MAPPED_MEMORY 1
typedef struct {
  uint64_t base, size;
} SimtsimRealRegion;

SimtsimLoadedDevice *simtsim_create_mapped_device(
    uint8_t **backing, uint64_t size, const SimtsimRealResources *resources,
    const SimtsimRealRegion *regions, uint32_t count);

/* Synchronous. Use one launch at a time per device. Keep code and permissions
 * stable during the launch. Groups are enumerated z first. CUDA groups may
 * run in parallel. CPU translation statistics are zero on CUDA.
 * args_addr points directly to the guest arguments. The optional outputs are
 * cleared on entry. A guest trap ends its group and later groups still run.
 * An engine error stops the launch and preserves an earlier first_trap. */
SimtsimRunResult simtsim_launch_loaded_kernel(SimtsimLoadedDevice *device,
                                              const SimtsimKernelLaunch *launch,
                                              SimtsimTrap *first_trap,
                                              SimtsimRealStats *stats);
/* Request a permanent stop for teardown. May be called repeatedly and
 * concurrently with a launch. A launch that observes the request returns
 * SIMTSIM_RUN_ENGINE_ERROR, preserving any earlier guest trap. Later launches
 * return that error immediately. Execution checks at native block boundaries;
 * an in-progress translation or block may finish first. */
void simtsim_request_stop(SimtsimLoadedDevice *device);
/* Wait for all calls on the device to return before destroying it. */
void simtsim_destroy_loaded_device(SimtsimLoadedDevice *device);

#ifdef __cplusplus
}
#endif
