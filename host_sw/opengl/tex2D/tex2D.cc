#include <glad/gles2.h>

#include <cstdio>
#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"
#include "texture.h"

static const int WIDTH = 640;
static const int HEIGHT = 480;
static const int NUM_VERTICES = 6;

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aTexCoord;
out vec2 vTexCoord;
void main() {
    vTexCoord = aTexCoord;
    gl_Position = vec4(aPos, 1.0);
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec2 vTexCoord;
out vec4 oColor;
uniform sampler2D uTex;
void main() {
    oColor = texture(uTex, vTexCoord);
}
)glsl";

// clang-format off
static const float aPos[] = {
  /* Triangle 1: Top-Left -> Top-Right -> Bottom-Right */
  -0.8f,  0.8f, 0.0f,   0.8f,  0.8f, 0.0f,   0.8f, -0.8f, 0.0f,
  /* Triangle 2: Bottom-Right -> Bottom-Left -> Top-Left */
   0.8f, -0.8f, 0.0f,  -0.8f, -0.8f, 0.0f,  -0.8f,  0.8f, 0.0f,
};

static const float aTexCoord[] = {
  /* Triangle 1 */
  0.0f, 0.0f,   1.0f, 0.0f,   1.0f, 1.0f,
  /* Triangle 2 */
  1.0f, 1.0f,   0.0f, 1.0f,   0.0f, 0.0f,
};
// clang-format on

struct Prog {
  GLuint vao;
  GLuint vbo_pos;
  GLuint vbo_tex;
};

static void init_prog(Prog &p) {
  glGenVertexArrays(1, &p.vao);
  glBindVertexArray(p.vao);

  glGenBuffers(1, &p.vbo_pos);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_pos);
  glBufferData(GL_ARRAY_BUFFER, sizeof(aPos), aPos, GL_STATIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(0);

  glGenBuffers(1, &p.vbo_tex);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_tex);
  glBufferData(GL_ARRAY_BUFFER, sizeof(aTexCoord), aTexCoord, GL_STATIC_DRAW);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(1);

  glBindVertexArray(0);
}

static void draw(const Prog &p, Shader &shader) {
  shader.use();
  glBindVertexArray(p.vao);
  glDrawArrays(GL_TRIANGLES, 0, NUM_VERTICES);
  glBindVertexArray(0);
}

static void close_prog(Prog &p) {
  glDeleteBuffers(1, &p.vbo_pos);
  glDeleteBuffers(1, &p.vbo_tex);
  glDeleteVertexArrays(1, &p.vao);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    printf("Usage: %s <texture_path> [result_image_name]\n", argv[0]);
    return 1;
  }

  const std::string output_path = argc >= 3 ? argv[2] : "result.png";

  Headless ctx(WIDTH, HEIGHT);
  Shader shader = Shader::from_string(vs_src, fs_src);
  Texture tex(argv[1]);

  Prog p;
  init_prog(p);

  shader.use();
  shader.set_int("uTex", 0);
  tex.use(GL_TEXTURE0);

  GpuTimer timer;
  timer.begin();
  ctx.clear(0.0f, 0.0f, 0.0f);
  draw(p, shader);
  timer.end();
  ctx.render_to_image(output_path);

  close_prog(p);
  return 0;
}
