#include "gpu_timer.h"

#include <glad/egl.h>
#include <glad/gles2.h>

#include <chrono>
#include <cstdio>
#include <cstring>

/* GL_EXT_disjoint_timer_query is not declared by the generated glad GLES
 * headers, so resolve its enums and entrypoints by hand. */
#define GL_QUERY_RESULT_EXT 0x8866
#define GL_TIME_ELAPSED_EXT 0x88BF
#define GL_GPU_DISJOINT_EXT 0x8FBB

using PFN_glGenQueriesEXT = void (*)(GLsizei, GLuint *);
using PFN_glDeleteQueriesEXT = void (*)(GLsizei, const GLuint *);
using PFN_glBeginQueryEXT = void (*)(GLenum, GLuint);
using PFN_glEndQueryEXT = void (*)(GLenum);
using PFN_glGetQueryObjectui64vEXT = void (*)(GLuint, GLenum, GLuint64 *);

static PFN_glGenQueriesEXT p_gen_queries = nullptr;
static PFN_glDeleteQueriesEXT p_delete_queries = nullptr;
static PFN_glBeginQueryEXT p_begin_query = nullptr;
static PFN_glEndQueryEXT p_end_query = nullptr;
static PFN_glGetQueryObjectui64vEXT p_get_query_u64 = nullptr;

/* Steady-clock nanoseconds, used by the wall-clock fallback. */
static int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

GpuTimer::GpuTimer() {
  const char *ext = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
  bool have_ext =
      ext != nullptr && std::strstr(ext, "GL_EXT_disjoint_timer_query");

  p_gen_queries = reinterpret_cast<PFN_glGenQueriesEXT>(
      eglGetProcAddress("glGenQueriesEXT"));
  p_delete_queries = reinterpret_cast<PFN_glDeleteQueriesEXT>(
      eglGetProcAddress("glDeleteQueriesEXT"));
  p_begin_query = reinterpret_cast<PFN_glBeginQueryEXT>(
      eglGetProcAddress("glBeginQueryEXT"));
  p_end_query =
      reinterpret_cast<PFN_glEndQueryEXT>(eglGetProcAddress("glEndQueryEXT"));
  p_get_query_u64 = reinterpret_cast<PFN_glGetQueryObjectui64vEXT>(
      eglGetProcAddress("glGetQueryObjectui64vEXT"));

  supported_ = have_ext && p_gen_queries && p_delete_queries && p_begin_query &&
               p_end_query && p_get_query_u64;
  if (supported_) {
    p_gen_queries(1, &query_);
  }
}

GpuTimer::~GpuTimer() {
  if (supported_ && query_ != 0) {
    p_delete_queries(1, &query_);
  }
}

bool GpuTimer::gpu_supported() const { return supported_; }

void GpuTimer::begin() {
  if (supported_) {
    p_begin_query(GL_TIME_ELAPSED_EXT, query_);
  } else {
    glFinish();
    wall_start_ns_ = now_ns();
  }
}

uint64_t GpuTimer::end() {
  uint64_t ns = 0;
  if (supported_) {
    p_end_query(GL_TIME_ELAPSED_EXT);
    /* Make sure the GPU has finished so the query result is available. */
    glFinish();
    GLint disjoint = 0;
    glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint);
    GLuint64 result = 0;
    p_get_query_u64(query_, GL_QUERY_RESULT_EXT, &result);
    ns = static_cast<uint64_t>(result);
    if (disjoint) {
      fprintf(stderr, "gpu timer disjoint event; frame_time is unreliable\n");
    }
  } else {
    glFinish();
    ns = static_cast<uint64_t>(now_ns() - wall_start_ns_);
  }
  printf("frame_time:%llu\n", static_cast<unsigned long long>(ns));
  return ns;
}
