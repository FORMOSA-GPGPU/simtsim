#include "x11_context.h"

#include <X11/Xutil.h>
#include <glad/egl.h>
#include <glad/gles2.h>

#include <cstdio>

#include "util.h"

/* X11 EGL platform token (not exposed by the bundled glad EGL loader) */
#ifndef EGL_PLATFORM_X11_EXT
#define EGL_PLATFORM_X11_EXT 0x31D5
#endif

/* Open the X11 display and the matching EGL X11 platform display */
X11Context::X11Context(int width, int height, const char *title)
    : width_(width), height_(height) {
  x11_display_ = XOpenDisplay(nullptr);
  if (x11_display_ == nullptr) {
    error("Unable to open X11 display (is DISPLAY set?)");
  }

  int egl_version = gladLoaderLoadEGL(nullptr);
  if (!egl_version) {
    error("Unable to load EGL");
  }

  /* Prefer the X11 platform display so EGL binds to our Xlib connection */
  if (eglGetPlatformDisplay != nullptr) {
    display_ =
        eglGetPlatformDisplay(EGL_PLATFORM_X11_EXT, x11_display_, nullptr);
  }
  if (display_ == EGL_NO_DISPLAY) {
    display_ = eglGetDisplay((EGLNativeDisplayType)x11_display_);
  }
  if (display_ == EGL_NO_DISPLAY) {
    error("Got no EGL display");
  }

  if (!eglInitialize(display_, nullptr, nullptr)) {
    error("Unable to initialize EGL");
  }
  egl_version = gladLoaderLoadEGL(display_);
  if (!egl_version) {
    error("Unable to reload EGL");
  }
  printf("Loaded EGL %d.%d\n", GLAD_VERSION_MAJOR(egl_version),
         GLAD_VERSION_MINOR(egl_version));

  const char *vendor = eglQueryString(display_, EGL_VENDOR);
  if (vendor) {
    printf("GFX Vendor: %s\n", vendor);
  }

  eglBindAPI(EGL_OPENGL_ES_API);

  // clang-format off
  EGLint config_attr[] = {
    EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
    EGL_BLUE_SIZE, 8,
    EGL_GREEN_SIZE, 8,
    EGL_RED_SIZE, 8,
    EGL_DEPTH_SIZE, 24,
    EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
    EGL_NONE
  };
  // clang-format on

  EGLConfig egl_config;
  EGLint num_config;
  eglChooseConfig(display_, config_attr, &egl_config, 1, &num_config);
  if (num_config == 0) {
    error("Failed to find a suitable EGL config");
  }

  /* Create an X11 window whose visual matches the chosen EGL config */
  EGLint native_visual_id = 0;
  eglGetConfigAttrib(display_, egl_config, EGL_NATIVE_VISUAL_ID,
                     &native_visual_id);

  XVisualInfo visual_template;
  visual_template.visualid = native_visual_id;
  int visual_count = 0;
  XVisualInfo *visual_info = XGetVisualInfo(x11_display_, VisualIDMask,
                                            &visual_template, &visual_count);
  if (visual_info == nullptr || visual_count == 0) {
    error("Failed to find an X11 visual for the EGL config");
  }

  Window root = DefaultRootWindow(x11_display_);
  Colormap colormap =
      XCreateColormap(x11_display_, root, visual_info->visual, AllocNone);

  XSetWindowAttributes window_attr;
  window_attr.colormap = colormap;
  window_attr.background_pixel = 0;
  window_attr.border_pixel = 0;
  window_attr.event_mask = ExposureMask | ButtonPressMask | ButtonReleaseMask |
                           PointerMotionMask | StructureNotifyMask |
                           KeyPressMask;

  x11_window_ = XCreateWindow(
      x11_display_, root, 0, 0, width_, height_, 0, visual_info->depth,
      InputOutput, visual_info->visual,
      CWColormap | CWBackPixel | CWBorderPixel | CWEventMask, &window_attr);
  XFree(visual_info);

  XStoreName(x11_display_, x11_window_, title);

  /* Pin the window to a fixed size so mouse coords map 1:1 to scene pixels */
  XSizeHints size_hints;
  size_hints.flags = PMinSize | PMaxSize;
  size_hints.min_width = size_hints.max_width = width_;
  size_hints.min_height = size_hints.max_height = height_;
  XSetWMNormalHints(x11_display_, x11_window_, &size_hints);

  wm_delete_window_ = XInternAtom(x11_display_, "WM_DELETE_WINDOW", False);
  XSetWMProtocols(x11_display_, x11_window_, &wm_delete_window_, 1);

  XMapWindow(x11_display_, x11_window_);

  surface_ = eglCreateWindowSurface(display_, egl_config,
                                    (EGLNativeWindowType)x11_window_, nullptr);
  if (surface_ == EGL_NO_SURFACE) {
    error("Failed to create EGL window surface");
  }

  EGLint context_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  context_ =
      eglCreateContext(display_, egl_config, EGL_NO_CONTEXT, context_attr);
  if (context_ == EGL_NO_CONTEXT) {
    error("Failed to create EGL context");
  }
  if (!eglMakeCurrent(display_, surface_, surface_, context_)) {
    error("eglMakeCurrent failed");
  }

  int gles_version = gladLoaderLoadGLES2();
  if (!gles_version) {
    error("Unable to load GLES");
  }
  printf("Loaded GLES %d.%d\n", GLAD_VERSION_MAJOR(gles_version),
         GLAD_VERSION_MINOR(gles_version));

  glViewport(0, 0, width_, height_);
}

bool X11Context::make_current() {
  return eglMakeCurrent(display_, surface_, surface_, context_);
}

void X11Context::clear(float r, float g, float b) {
  glClearColor(r, g, b, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void X11Context::swap_buffers() { eglSwapBuffers(display_, surface_); }

Display *X11Context::display() const { return x11_display_; }

Window X11Context::window() const { return x11_window_; }

Atom X11Context::wm_delete_atom() const { return wm_delete_window_; }

X11Context::~X11Context() {
  eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  if (context_ != EGL_NO_CONTEXT) {
    eglDestroyContext(display_, context_);
  }
  if (surface_ != EGL_NO_SURFACE) {
    eglDestroySurface(display_, surface_);
  }
  if (display_ != EGL_NO_DISPLAY) {
    eglTerminate(display_);
  }
  if (x11_window_ != 0) {
    XDestroyWindow(x11_display_, x11_window_);
  }
  if (x11_display_ != nullptr) {
    XCloseDisplay(x11_display_);
  }
}
