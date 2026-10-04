#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <glad/gles2.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>

#include "gltf_scene.h"
#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"
#include "x11_context.h"

#ifndef PIXAR_GLB_PATH
#define PIXAR_GLB_PATH "pixar.glb"
#endif

namespace fs = std::filesystem;

static const int WIDTH = 640;
static const int HEIGHT = 480;

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
out vec3 vNormal;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
void main() {
    vNormal = mat3(uModel) * aNormal;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec3 vNormal;
out vec4 fragColor;
uniform vec3 uLightDir;
uniform vec4 uBaseColor;
void main() {
    vec3 n = normalize(vNormal);
    float diff = max(dot(n, normalize(uLightDir)), 0.0);
    float lighting = 0.35 + 0.65 * diff;
    fragColor = vec4(uBaseColor.rgb * lighting, uBaseColor.a);
}
)glsl";

static const char *flat_vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)glsl";

static const char *flat_fs_src = R"glsl(#version 300 es
precision mediump float;
out vec4 fragColor;
void main() {
    fragColor = vec4(0.9, 0.9, 0.92, 1.0);
}
)glsl";

struct CoverRect {
  GLuint vao = 0;
  GLuint vbo = 0;
};

struct Args {
  bool window = true;
  std::string out = "pixar.gif";
  int fps = 30;
};

/* Parse --window / --frames / --out <path> / --fps <n>. */
static Args parse_args(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--window") {
      a.window = true;
    } else if (arg == "--frames") {
      a.window = false;
    } else if (arg == "--out" && i + 1 < argc) {
      a.out = argv[++i];
    } else if (arg == "--fps" && i + 1 < argc) {
      a.fps = std::atoi(argv[++i]);
    } else {
      fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      fprintf(stderr,
              "usage: gl_pixar [--window | --frames --out FILE --fps N]\n");
      exit(1);
    }
  }
  if (a.fps <= 0) {
    a.fps = 30;
  }
  return a;
}

/* World-space AABB of one primitive at the current evaluation. */
static void prim_world_aabb(GltfScene &scene, const GltfScene::Primitive &p,
                            glm::vec3 &mn, glm::vec3 &mx) {
  glm::mat4 m = scene.node_world(p.node);
  mn = glm::vec3(1e9f);
  mx = glm::vec3(-1e9f);
  for (int c = 0; c < 8; ++c) {
    glm::vec3 lc((c & 1) ? p.local_max.x : p.local_min.x,
                 (c & 2) ? p.local_max.y : p.local_min.y,
                 (c & 4) ? p.local_max.z : p.local_min.z);
    glm::vec3 w = glm::vec3(m * glm::vec4(lc, 1.0f));
    mn = glm::min(mn, w);
    mx = glm::max(mx, w);
  }
}

/* Frame on the "PIXAR" lettering so the word is centred in the shot, viewed
 * from a low, near-frontal angle. The lamp hops in from the right and, in its
 * final pose on the "I", bows its head toward this low front camera, so it
 * reads as looking into the lens. */
static glm::mat4 make_view(GltfScene &scene) {
  glm::vec3 lo(1e9f), hi(-1e9f);
  for (const GltfScene::Primitive &p : scene.primitives()) {
    /* Nodes 0 ("words") and 1 ("word_I") are the lettering. */
    if (p.node != 0 && p.node != 1) {
      continue;
    }
    glm::vec3 mn, mx;
    prim_world_aabb(scene, p, mn, mx);
    lo = glm::min(lo, mn);
    hi = glm::max(hi, mx);
  }

  glm::vec3 center = 0.5f * (lo + hi);
  float radius = 0.5f * glm::length(hi - lo);
  if (radius < 1e-4f) {
    radius = 1.0f;
  }
  glm::vec3 dir = glm::normalize(glm::vec3(0.0f, 0.12f, 1.0f));
  glm::vec3 eye = center + dir * (radius * 3.2f);
  return glm::lookAt(eye, center, glm::vec3(0.0f, 1.0f, 0.0f));
}

/* Draw the whole scene at the current animation evaluation. */
static void render_scene(GltfScene &scene, Shader &shader) {
  for (const GltfScene::Primitive &p : scene.primitives()) {
    /* Node 2 ("floor") is a huge backdrop plane that extends behind the
     * camera. The simulator pipeline has no clipping, so its near-plane
     * triangles project to garbage and fill half the screen; skip it. */
    if (p.node == 2) {
      continue;
    }
    shader.set_mat4("uModel", scene.node_world(p.node));
    shader.set_vec4("uBaseColor", p.base_color);
    glBindVertexArray(p.vao);
    glDrawArrays(GL_TRIANGLES, 0, p.count);
    glBindVertexArray(0);
  }
}

/* Compute the world-space AABB of all primitives belonging to target_node. */
static void node_world_aabb(GltfScene &scene, int target_node, glm::vec3 &mn,
                            glm::vec3 &mx) {
  mn = glm::vec3(1e9f);
  mx = glm::vec3(-1e9f);
  for (const GltfScene::Primitive &p : scene.primitives()) {
    if (p.node != target_node) {
      continue;
    }
    glm::vec3 pmn, pmx;
    prim_world_aabb(scene, p, pmn, pmx);
    mn = glm::min(mn, pmn);
    mx = glm::max(mx, pmx);
  }
}

/* Build a static quad that masks the I letter as it sinks below its rest
 * position. */
static CoverRect make_cover_rect(GltfScene &scene) {
  glm::vec3 mn, mx;
  node_world_aabb(scene, 1, mn, mx);

  float margin = (mx.x - mn.x) * 0.15f;
  float cover_z = mx.z + 1.0f;
  float top_y = mn.y;
  float bot_y = mn.y - 20.0f;
  float min_x = mn.x - margin;
  float max_x = mx.x + margin;

  float verts[18] = {
      min_x, bot_y, cover_z, max_x, bot_y, cover_z, max_x, top_y, cover_z,
      min_x, bot_y, cover_z, max_x, top_y, cover_z, min_x, top_y, cover_z,
  };

  CoverRect r;
  glGenVertexArrays(1, &r.vao);
  glGenBuffers(1, &r.vbo);
  glBindVertexArray(r.vao);
  glBindBuffer(GL_ARRAY_BUFFER, r.vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  glBindVertexArray(0);
  return r;
}

static void render_cover(const CoverRect &cover, Shader &flat_shader,
                         const glm::mat4 &vp) {
  flat_shader.use();
  flat_shader.set_mat4("uMVP", vp);
  glBindVertexArray(cover.vao);
  glDrawArrays(GL_TRIANGLES, 0, 6);
  glBindVertexArray(0);
}

/* Render every frame offscreen, then assemble a GIF with ffmpeg. */
static int run_frames(const Args &args) {
  Headless ctx(WIDTH, HEIGHT);
  GltfScene scene(PIXAR_GLB_PATH);
  Shader shader = Shader::from_string(vs_src, fs_src);
  Shader flat_shader = Shader::from_string(flat_vs_src, flat_fs_src);

  scene.evaluate(0.0f);
  glm::mat4 proj = glm::perspective(
      glm::radians(40.0f),
      static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), 0.05f, 200.0f);
  glm::mat4 view = make_view(scene);
  glm::mat4 vp = proj * view;
  CoverRect cover = make_cover_rect(scene);

  shader.use();
  shader.set_mat4("uProj", proj);
  shader.set_mat4("uView", view);
  shader.set_vec3("uLightDir", glm::normalize(glm::vec3(0.4f, 0.8f, 0.6f)));

  fs::path frame_dir =
      fs::temp_directory_path() /
      ("pixar_frames_" + std::to_string(static_cast<long>(getpid())));
  fs::create_directories(frame_dir);

  float duration = scene.duration();
  int frames = std::max(1, static_cast<int>(duration * args.fps + 0.5f));
  printf("Rendering %d frames (%.2fs @ %d fps)\n", frames, duration, args.fps);

  GpuTimer timer;
  for (int f = 0; f < frames; ++f) {
    float t = static_cast<float>(f) / static_cast<float>(args.fps);
    scene.evaluate(t);
    timer.begin();
    ctx.clear(0.9f, 0.9f, 0.92f);
    shader.use();
    render_scene(scene, shader);
    render_cover(cover, flat_shader, vp);
    timer.end();
    char name[64];
    snprintf(name, sizeof(name), "frame_%04d.png", f);
    ctx.render_to_image((frame_dir / name).string());
  }

  std::string pattern = (frame_dir / "frame_%04d.png").string();
  std::string palette = (frame_dir / "palette.png").string();
  char cmd[1024];

  snprintf(cmd, sizeof(cmd),
           "ffmpeg -y -framerate %d -i \"%s\" -vf palettegen=stats_mode=full "
           "\"%s\"",
           args.fps, pattern.c_str(), palette.c_str());
  if (system(cmd) != 0) {
    fprintf(stderr, "ffmpeg palette generation failed\n");
    return 1;
  }

  snprintf(cmd, sizeof(cmd),
           "ffmpeg -y -framerate %d -i \"%s\" -i \"%s\" -lavfi "
           "\"paletteuse=dither=bayer\" -loop 0 \"%s\"",
           args.fps, pattern.c_str(), palette.c_str(), args.out.c_str());
  if (system(cmd) != 0) {
    fprintf(stderr, "ffmpeg gif assembly failed\n");
    return 1;
  }

  std::error_code ec;
  fs::remove_all(frame_dir, ec);
  glDeleteVertexArrays(1, &cover.vao);
  glDeleteBuffers(1, &cover.vbo);
  printf("Wrote %s\n", args.out.c_str());
  return 0;
}

/* Animate in an on-screen X11 window until closed or Esc is pressed. */
static int run_window(const Args &) {
  X11Context ctx(WIDTH, HEIGHT, "pixar");
  glEnable(GL_DEPTH_TEST);
  glViewport(0, 0, WIDTH, HEIGHT);

  GltfScene scene(PIXAR_GLB_PATH);
  Shader shader = Shader::from_string(vs_src, fs_src);
  Shader flat_shader = Shader::from_string(flat_vs_src, flat_fs_src);

  scene.evaluate(0.0f);
  glm::mat4 proj = glm::perspective(
      glm::radians(40.0f),
      static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), 0.05f, 200.0f);
  glm::mat4 view = make_view(scene);
  glm::mat4 vp = proj * view;
  CoverRect cover = make_cover_rect(scene);

  shader.use();
  shader.set_mat4("uProj", proj);
  shader.set_mat4("uView", view);
  shader.set_vec3("uLightDir", glm::normalize(glm::vec3(0.4f, 0.8f, 0.6f)));

  Display *dpy = ctx.display();
  float duration = scene.duration();
  if (duration <= 0.0f) {
    duration = 1.0f;
  }
  auto start = std::chrono::steady_clock::now();
  bool running = true;

  while (running) {
    while (XPending(dpy)) {
      XEvent ev;
      XNextEvent(dpy, &ev);
      if (ev.type == ClientMessage &&
          static_cast<Atom>(ev.xclient.data.l[0]) == ctx.wm_delete_atom()) {
        running = false;
      } else if (ev.type == KeyPress &&
                 XLookupKeysym(&ev.xkey, 0) == XK_Escape) {
        running = false;
      }
    }
    if (!running) {
      break;
    }

    auto now = std::chrono::steady_clock::now();
    float elapsed = std::chrono::duration<float>(now - start).count();
    float t = std::fmod(elapsed, duration);

    scene.evaluate(t);
    ctx.clear(0.9f, 0.9f, 0.92f);
    shader.use();
    render_scene(scene, shader);
    render_cover(cover, flat_shader, vp);
    ctx.swap_buffers();
  }
  glDeleteVertexArrays(1, &cover.vao);
  glDeleteBuffers(1, &cover.vbo);
  return 0;
}

int main(int argc, char **argv) {
  Args args = parse_args(argc, argv);
  return args.window ? run_window(args) : run_frames(args);
}
