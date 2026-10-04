#include "headless.h"

#include <dlfcn.h>
#include <glad/egl.h>
#include <glad/gles2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "util.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

/* EGL_EXT_platform_device / EGL_EXT_device_enumeration entrypoints are not
 * declared by the generated glad headers, so resolve them by hand. */
#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#endif
using PFN_eglQueryDevicesEXT = EGLBoolean (*)(EGLint, EGLDeviceEXT *, EGLint *);
using PFN_eglGetPlatformDisplayEXT = EGLDisplay (*)(EGLenum, void *,
                                                    const EGLint *);

Headless::Headless(int width, int height) : width_(width), height_(height) {
  stbi_flip_vertically_on_write(1);

  /* native-gl selects the EGL device platform so the program runs on the real
   * GPU; everything else uses the Mesa surfaceless pbuffer path unchanged. */
  const char *platform = getenv("HEADLESS_EGL_PLATFORM");
  if (platform != nullptr && std::strcmp(platform, "device") == 0) {
    init_device_fbo();
  } else {
    init_surfaceless_pbuffer();
  }

  const char *vendor = eglQueryString(display_, EGL_VENDOR);
  if (vendor) {
    printf("GFX Vendor: %s\n", vendor);
  }

  glEnable(GL_DEPTH_TEST);
  glViewport(0, 0, width_, height_);
  glDepthRangef(0.0f, 1.0f);
}

/* Mesa software path: surfaceless platform with a pbuffer surface. */
void Headless::init_surfaceless_pbuffer() {
  if (strlen(EGL_VENDOR_PATH) != 0) {
    setenv("__EGL_VENDOR_LIBRARY_FILENAMES", EGL_VENDOR_PATH, 1);
  }
  setenv("EGL_PLATFORM", "surfaceless", 0);

  int egl_version = gladLoaderLoadEGL(NULL);
  if (!egl_version) {
    error("Unable to load EGL");
  }
  printf("Loaded EGL %d.%d on first load\n", GLAD_VERSION_MAJOR(egl_version),
         GLAD_VERSION_MINOR(egl_version));

  display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display_ == EGL_NO_DISPLAY) {
    error("Got no EGL display");
  }

  if (!eglInitialize(display_, NULL, NULL)) {
    error("Unable to initialize EGL");
  }
  egl_version = gladLoaderLoadEGL(display_);
  if (!egl_version) {
    error("Unable to reload EGL");
  }
  printf("Loaded EGL %d.%d after reload\n", GLAD_VERSION_MAJOR(egl_version),
         GLAD_VERSION_MINOR(egl_version));

  eglBindAPI(EGL_OPENGL_ES_API);

  // clang-format off
  EGLint config_attr[] = {
    EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
    EGL_BLUE_SIZE, 8,
    EGL_GREEN_SIZE, 8,
    EGL_RED_SIZE, 8,
    EGL_DEPTH_SIZE, 32,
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

  EGLint pbuf_attr[] = {EGL_WIDTH, width_, EGL_HEIGHT, height_, EGL_NONE};
  surface_ = eglCreatePbufferSurface(display_, egl_config, pbuf_attr);
  if (surface_ == EGL_NO_SURFACE) {
    error("Failed to create EGL surface");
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
}

/* Native GPU path: EGL device platform with a surfaceless context that renders
 * into an offscreen FBO. The device platform exposes no window-system surface,
 * so a pbuffer-style default framebuffer is unavailable on this driver. */
void Headless::init_device_fbo() {
  /* glad's loader cannot bootstrap its entrypoints from libglvnd without an
   * already-initialised display (its core-version probe fails on EGL_NO_DISPLAY
   * and it then never wires up eglGetProcAddress/eglInitialize). So resolve the
   * device-enumeration extension directly through libEGL, bring up an
   * initialised device display by hand, and only then let glad perform its
   * authoritative load against that live display. */
  void *egl_lib = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (egl_lib == nullptr) {
    error(std::string("Unable to dlopen libEGL.so.1: ") + dlerror());
  }
  auto get_proc = reinterpret_cast<PFNEGLGETPROCADDRESSPROC>(
      dlsym(egl_lib, "eglGetProcAddress"));
  if (get_proc == nullptr) {
    error("libEGL has no eglGetProcAddress");
  }

  auto query_devices =
      reinterpret_cast<PFN_eglQueryDevicesEXT>(get_proc("eglQueryDevicesEXT"));
  auto get_platform_display = reinterpret_cast<PFN_eglGetPlatformDisplayEXT>(
      get_proc("eglGetPlatformDisplayEXT"));
  auto initialize =
      reinterpret_cast<PFNEGLINITIALIZEPROC>(get_proc("eglInitialize"));
  if (query_devices == nullptr || get_platform_display == nullptr ||
      initialize == nullptr) {
    error("EGL device platform not supported by the driver");
  }

  EGLDeviceEXT devices[8];
  EGLint num_devices = 0;
  if (!query_devices(8, devices, &num_devices) || num_devices == 0) {
    error("No EGL devices found");
  }

  display_ = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[0], nullptr);
  if (display_ == EGL_NO_DISPLAY) {
    error("Got no EGL device display");
  }
  if (!initialize(display_, NULL, NULL)) {
    error("Unable to initialize EGL");
  }
  int egl_version = gladLoaderLoadEGL(display_);
  if (!egl_version) {
    error("Unable to reload EGL");
  }
  printf("Loaded EGL %d.%d on device platform\n",
         GLAD_VERSION_MAJOR(egl_version), GLAD_VERSION_MINOR(egl_version));

  eglBindAPI(EGL_OPENGL_ES_API);

  // clang-format off
  EGLint config_attr[] = {
    EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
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

  EGLint context_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  context_ =
      eglCreateContext(display_, egl_config, EGL_NO_CONTEXT, context_attr);
  if (context_ == EGL_NO_CONTEXT) {
    error("Failed to create EGL context");
  }
  surface_ = EGL_NO_SURFACE;
  if (!eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_)) {
    error("eglMakeCurrent failed");
  }

  int gles_version = gladLoaderLoadGLES2();
  if (!gles_version) {
    error("Unable to load GLES");
  }
  printf("Loaded GLES %d.%d\n", GLAD_VERSION_MAJOR(gles_version),
         GLAD_VERSION_MINOR(gles_version));

  glGenFramebuffers(1, &fbo_);
  glBindFramebuffer(GL_FRAMEBUFFER, fbo_);

  glGenRenderbuffers(1, &color_rb_);
  glBindRenderbuffer(GL_RENDERBUFFER, color_rb_);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width_, height_);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                            GL_RENDERBUFFER, color_rb_);

  glGenRenderbuffers(1, &depth_rb_);
  glBindRenderbuffer(GL_RENDERBUFFER, depth_rb_);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width_, height_);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                            GL_RENDERBUFFER, depth_rb_);

  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
    error("Offscreen framebuffer is incomplete");
  }
}

bool Headless::clear() { return clear(0, 0, 0); }

bool Headless::clear(float r, float g, float b) {
  glClearColor(r, g, b, 1);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  return true;
}

bool Headless::make_current() {
  return eglMakeCurrent(display_, surface_, surface_, context_);
}

bool Headless::render_to_image(const std::string &filename) {
  auto buf = read_pixel();
  return stbi_write_png(filename.c_str(), width_, height_, 4, buf->data(),
                        width_ * 4);
}

Headless::buf_t Headless::read_pixel() {
  glFinish();
  buf_t buf_ = std::make_unique<std::vector<uint8_t>>(width_ * height_ * 4);
  glReadPixels(0, 0, width_, height_, GL_RGBA, GL_UNSIGNED_BYTE,
               (*buf_).data());
  return buf_;
}

Headless::~Headless() {
  if (fbo_ != 0) {
    glDeleteFramebuffers(1, &fbo_);
  }
  if (color_rb_ != 0) {
    glDeleteRenderbuffers(1, &color_rb_);
  }
  if (depth_rb_ != 0) {
    glDeleteRenderbuffers(1, &depth_rb_);
  }
  eglDestroyContext(display_, context_);
  if (surface_ != EGL_NO_SURFACE) {
    eglDestroySurface(display_, surface_);
  }
  eglTerminate(display_);
}
