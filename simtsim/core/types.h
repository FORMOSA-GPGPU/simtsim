#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#ifndef __CUDACC_RTC__
typedef struct Dim3 {
#ifdef __cplusplus
  Dim3(unsigned int x) : x(x), y(1), z(1) {}
  Dim3(unsigned int x, unsigned int y) : x(x), y(y), z(1) {}
  Dim3(unsigned int x, unsigned int y, unsigned int z) : x(x), y(y), z(z) {}
#endif
  unsigned int x;
  unsigned int y;
  unsigned int z;
} Dim3;
#endif

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

typedef signed char int8_t;
typedef int int32_t;
typedef long long int64_t;
#else
#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif
#endif

typedef struct {
  uint32_t dim;
  uint32_t wg_id[3];
  uint32_t local_size[3];
  uint32_t num_groups[3];
  uint32_t global_offset[3];
  uint32_t num_threads;
  uint64_t trampoline;
  uint64_t kargs;
  uint64_t stack_base;
  uint32_t stack_size;
  uint64_t local_mem_base;
  uint64_t local_mem_size;
  uint64_t printf_buffer;
  uint64_t printf_buffer_position;
  uint32_t printf_buffer_capacity;
  uint32_t reserved0;
} WGInfo;

/* Device side mirror of TraceStats. Every guest warp owns a private column of
   a structure of arrays, counters[field * num_slots + slot], so the probes
   never need an atomic and the leaders of one host warp update adjacent words.
   The host sums the columns after the launch. TRACE_IC_COUNT is checked
   against IC_COUNT on the host. */
#define TRACE_IC_COUNT 9

#ifndef SIMTSIM_WARP_SIZE
#define SIMTSIM_WARP_SIZE 4
#endif

enum {
  TRACE_F_INSTR = 0,
  TRACE_F_LANE_HIST = TRACE_F_INSTR + TRACE_IC_COUNT,
  TRACE_F_MEM_WARP = TRACE_F_LANE_HIST + SIMTSIM_WARP_SIZE + 1,
  TRACE_F_MEM_LANE,
  TRACE_F_MEM_LINE,
  TRACE_F_COUNT
};

#ifdef __cplusplus
}
#endif
