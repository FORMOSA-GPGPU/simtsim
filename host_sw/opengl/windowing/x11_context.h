#pragma once

#include <X11/Xlib.h>
#include <glad/egl.h>

/* Creates an on-screen X11 window backed by an EGL OpenGL ES 3 context.
 * This is the windowed counterpart to glhelper's Headless class: instead of a
 * surfaceless PBuffer it presents to a real window, which routes the gpusim
 * driver through its flush_frontbuffer path on every swap. */
class X11Context {
 public:
  X11Context() = delete;
  X11Context(int width, int height, const char *title);
  ~X11Context();

  bool make_current();
  void clear(float r, float g, float b);
  void swap_buffers();

  Display *display() const;
  Window window() const;
  Atom wm_delete_atom() const;

 private:
  int width_;
  int height_;

  Display *x11_display_ = nullptr;
  Window x11_window_ = 0;
  Atom wm_delete_window_ = 0;

  EGLDisplay display_ = EGL_NO_DISPLAY;
  EGLSurface surface_ = EGL_NO_SURFACE;
  EGLContext context_ = EGL_NO_CONTEXT;
};
