#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  SIMTSIM_REAL_FETCH,
  SIMTSIM_REAL_LOAD,
  SIMTSIM_REAL_STORE,
  SIMTSIM_REAL_ATOMIC,
  SIMTSIM_REAL_PAYLOAD /* Command processor access to printf metadata or status.
                        */
} SimtsimRealAccess;

typedef struct {
  uint8_t *backing; /* Eight-byte aligned, shared for the entire launch. */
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

enum {
  SIMTSIM_REAL_SUCCESS = 1,
  SIMTSIM_REAL_BAD_DIMENSION = 2,
  SIMTSIM_REAL_EXCEPTION = 3,
  SIMTSIM_REAL_UNKNOWN_ERROR = 4
};

/* Synchronously execute one 64-byte FORMOSA Host ABI v3 KernelDispatchPacket.
 * The caller owns the ring and completion token. The result is a kernel
 * completion code. A valid nonzero kernel_status receives the first guest
 * trap (mcause, mepc, mtval), or zeros if no group trapped. Groups run z first
 * and share a translation cache for this packet. Code and permissions must
 * stay stable during execution. device_cycle and stats are optional. */
uint16_t simtsim_real_dispatch_packet(const SimtsimRealMemory *memory,
                                      const SimtsimRealResources *resources,
                                      const void *packet,
                                      uint64_t *device_cycle,
                                      SimtsimRealStats *stats);

#ifdef __cplusplus
}
#endif
