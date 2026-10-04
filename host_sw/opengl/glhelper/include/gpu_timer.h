#pragma once

#include <cstdint>

/* Measures the GPU render time of the work issued between begin() and end().
 *
 * On drivers that expose GL_EXT_disjoint_timer_query (e.g. the native NVIDIA
 * GLES driver) this reports pure GPU time via a GL_TIME_ELAPSED query. On
 * drivers without the extension (the Mesa softpipe / gpusim software paths) it
 * falls back to glFinish() + wall-clock time so the same binary still reports a
 * number. end() prints a "frame_time:<ns>" line and returns the nanoseconds. */
class GpuTimer {
 public:
  GpuTimer();
  ~GpuTimer();
  void begin();
  uint64_t end();
  bool gpu_supported() const;

 private:
  unsigned int query_ = 0;
  bool supported_ = false;
  int64_t wall_start_ns_ = 0;
};
