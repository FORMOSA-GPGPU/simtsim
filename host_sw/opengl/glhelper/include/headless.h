#pragma once

#include <glad/egl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class Headless {
 public:
  Headless() = delete;
  Headless(int width, int height);
  ~Headless();
  bool clear();
  bool clear(float r, float g, float b);
  bool make_current();
  bool render_to_image(const std::string &filename);

 private:
  int width_;
  int height_;
  EGLDisplay display_;
  EGLSurface surface_;
  EGLContext context_;

  /* Offscreen render target used by the EGL device-platform path (native GPU),
   * where there is no window-system framebuffer. Zero on the surfaceless
   * pbuffer path. */
  unsigned int fbo_ = 0;
  unsigned int color_rb_ = 0;
  unsigned int depth_rb_ = 0;

  void init_surfaceless_pbuffer();
  void init_device_fbo();

  using buf_t = std::unique_ptr<std::vector<uint8_t>>;
  buf_t read_pixel();
  buf_t flip_vertical(buf_t b);
};
