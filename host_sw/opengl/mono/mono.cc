#include <glad/gles2.h>

#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"

static const int WIDTH = 640;
static const int HEIGHT = 480;

// clang-format off
static const float vertices[] = {
    /* pos (vec4)               color (vec4) */
     0.0f, -0.9f, 0.0f, 1.0f,  1.0f, 0.0f, 0.0f, 1.0f,
    -0.9f,  0.9f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f, 1.0f,
     0.9f,  0.9f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f, 1.0f,
};
// clang-format on

static const char *vs_src = R"glsl(#version 300 es
layout(location = 0) in vec4 pos;
layout(location = 1) in vec4 color;
out vec4 v_color;
void main() {
    gl_Position = pos;
    v_color = color;
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 frag_color;
void main() {
    frag_color = v_color;
}
)glsl";

struct Prog {
  GLuint vao;
  GLuint vbo;
};

static void init_prog(Prog &p) {
  glGenVertexArrays(1, &p.vao);
  glBindVertexArray(p.vao);

  glGenBuffers(1, &p.vbo);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

  const int stride = 8 * sizeof(float);
  glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, stride, (void *)0);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, stride,
                        (void *)(4 * sizeof(float)));
  glEnableVertexAttribArray(1);

  glBindVertexArray(0);
}

static void draw(const Prog &p, Shader &shader) {
  shader.use();
  glBindVertexArray(p.vao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindVertexArray(0);
}

static void close_prog(Prog &p) {
  glDeleteBuffers(1, &p.vbo);
  glDeleteVertexArrays(1, &p.vao);
}

int main(int argc, char **argv) {
  const std::string output_path = argc >= 2 ? argv[1] : "result.png";
  Headless ctx(WIDTH, HEIGHT);
  Shader shader = Shader::from_string(vs_src, fs_src);

  Prog p;
  init_prog(p);

  GpuTimer timer;
  timer.begin();
  ctx.clear(0.3f, 0.1f, 0.3f);
  draw(p, shader);
  timer.end();
  ctx.render_to_image(output_path);

  close_prog(p);
  return 0;
}
