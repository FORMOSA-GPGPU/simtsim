#pragma once

/* Warp size is a compile-time constant selected with the CMake option
 * SIMTSIM_WARP_SIZE. Only the AOT SIMD and AOT CUDA paths support sizes
 * other than 4; the remaining paths are guarded at device creation. */
#ifndef SIMTSIM_WARP_SIZE
#define SIMTSIM_WARP_SIZE 4
#endif

#define NUM_THREADS SIMTSIM_WARP_SIZE

static_assert(NUM_THREADS == 4 || NUM_THREADS == 8 || NUM_THREADS == 16 ||
                  NUM_THREADS == 32 || NUM_THREADS == 64,
              "SIMTSIM_WARP_SIZE must be 4, 8, 16, 32 or 64");
