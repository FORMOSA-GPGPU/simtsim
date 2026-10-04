#include <glad/gles2.h>

#include <cmath>
#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"

static const int WIDTH = 640;
static const int HEIGHT = 480;
static const int NUM_VERTICES = 36;

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
out vec3 vColor;
void main() {
    gl_Position = vec4(aPos, 1.0);
    vColor = aColor;
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec3 vColor;
out vec4 oColor;
void main() {
    oColor = vec4(vColor, 1.0);
}
)glsl";

static void rotate_y(float *verts, int count, float degrees) {
  float rad = degrees * (float)M_PI / 180.0f;
  float c = cosf(rad);
  float s = sinf(rad);
  for (int i = 0; i < count * 3; i += 3) {
    float x = verts[i];
    float z = verts[i + 2];
    verts[i] = x * c + z * s;
    verts[i + 2] = -x * s + z * c;
  }
}

static void rotate_x(float *verts, int count, float degrees) {
  float rad = degrees * (float)M_PI / 180.0f;
  float c = cosf(rad);
  float s = sinf(rad);
  for (int i = 0; i < count * 3; i += 3) {
    float y = verts[i + 1];
    float z = verts[i + 2];
    verts[i + 1] = y * c - z * s;
    verts[i + 2] = y * s + z * c;
  }
}

struct Prog {
  GLuint vao;
  GLuint vbo_pos;
  GLuint vbo_color;
};

static void init_prog(Prog &p, const float *pos, const float *color) {
  glGenVertexArrays(1, &p.vao);
  glBindVertexArray(p.vao);

  glGenBuffers(1, &p.vbo_pos);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_pos);
  glBufferData(GL_ARRAY_BUFFER, NUM_VERTICES * 3 * sizeof(float), pos,
               GL_STATIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(0);

  glGenBuffers(1, &p.vbo_color);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_color);
  glBufferData(GL_ARRAY_BUFFER, NUM_VERTICES * 3 * sizeof(float), color,
               GL_STATIC_DRAW);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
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
  glDeleteBuffers(1, &p.vbo_color);
  glDeleteVertexArrays(1, &p.vao);
}

int main(int argc, char **argv) {
  const std::string output_path = argc >= 2 ? argv[1] : "result.png";
  Headless ctx(WIDTH, HEIGHT);
  Shader shader = Shader::from_string(vs_src, fs_src);

  // clang-format off
  float aPos[] = {
    /* FRONT FACE */
    -0.5f, -0.5f, 0.5f,   0.5f,  0.5f, 0.5f,   0.5f, -0.5f, 0.5f,
     0.5f,  0.5f, 0.5f,  -0.5f, -0.5f, 0.5f,  -0.5f,  0.5f, 0.5f,

    /* BACK FACE */
    -0.5f, -0.5f,  -0.5f,   0.5f,  0.5f,  -0.5f,  -0.5f,  0.5f,  -0.5f,
     0.5f,  0.5f,  -0.5f,  -0.5f, -0.5f,  -0.5f,   0.5f, -0.5f,  -0.5f,

    /* TOP FACE */
    -0.5f,  0.5f,  -0.5f,   0.5f,  0.5f, 0.5f,  -0.5f,  0.5f, 0.5f,
     0.5f,  0.5f, 0.5f,  -0.5f,  0.5f,  -0.5f,   0.5f,  0.5f,  -0.5f,

    /* BOTTOM FACE */
    -0.5f, -0.5f,  -0.5f,   0.5f, -0.5f, 0.5f,   0.5f, -0.5f,  -0.5f,
     0.5f, -0.5f, 0.5f,  -0.5f, -0.5f,  -0.5f,  -0.5f, -0.5f, 0.5f,

    /* RIGHT FACE */
     0.5f, -0.5f,  -0.5f,   0.5f,  0.5f, 0.5f,   0.5f,  0.5f,  -0.5f,
     0.5f,  0.5f, 0.5f,   0.5f, -0.5f,  -0.5f,   0.5f, -0.5f, 0.5f,

    /* LEFT FACE */
    -0.5f, -0.5f,  -0.5f,  -0.5f,  0.5f, 0.5f,  -0.5f, -0.5f, 0.5f,
    -0.5f,  0.5f, 0.5f,  -0.5f, -0.5f,  -0.5f,  -0.5f,  0.5f,  -0.5f,
  };

  float aColor[] = {
    /* FRONT FACE: Medium Brightness */
    0.9f, 0.45f, 0.0f,  0.9f, 0.45f, 0.0f,  0.9f, 0.45f, 0.0f,
    0.9f, 0.45f, 0.0f,  0.9f, 0.45f, 0.0f,  0.9f, 0.45f, 0.0f,

    /* BACK FACE: Dark */
    0.4f, 0.2f, 0.0f,   0.4f, 0.2f, 0.0f,   0.4f, 0.2f, 0.0f,
    0.4f, 0.2f, 0.0f,   0.4f, 0.2f, 0.0f,   0.4f, 0.2f, 0.0f,

    /* TOP FACE: Brightest */
    1.0f, 0.5f, 0.0f,   1.0f, 0.5f, 0.0f,   1.0f, 0.5f, 0.0f,
    1.0f, 0.5f, 0.0f,   1.0f, 0.5f, 0.0f,   1.0f, 0.5f, 0.0f,

    /* BOTTOM FACE: Darkest Shadow */
    0.2f, 0.1f, 0.0f,   0.2f, 0.1f, 0.0f,   0.2f, 0.1f, 0.0f,
    0.2f, 0.1f, 0.0f,   0.2f, 0.1f, 0.0f,   0.2f, 0.1f, 0.0f,

    /* RIGHT FACE: Medium-Dark */
    0.7f, 0.35f, 0.0f,  0.7f, 0.35f, 0.0f,  0.7f, 0.35f, 0.0f,
    0.7f, 0.35f, 0.0f,  0.7f, 0.35f, 0.0f,  0.7f, 0.35f, 0.0f,

    /* LEFT FACE: Dark */
    0.5f, 0.25f, 0.0f,  0.5f, 0.25f, 0.0f,  0.5f, 0.25f, 0.0f,
    0.5f, 0.25f, 0.0f,  0.5f, 0.25f, 0.0f,  0.5f, 0.25f, 0.0f,
  };
  // clang-format on

  rotate_y(aPos, NUM_VERTICES, 30.0f);
  rotate_x(aPos, NUM_VERTICES, 45.0f);

  Prog p;
  init_prog(p, aPos, aColor);

  GpuTimer timer;
  timer.begin();
  ctx.clear(0.0f, 0.0f, 0.0f);
  draw(p, shader);
  timer.end();
  ctx.render_to_image(output_path);

  close_prog(p);
  return 0;
}
