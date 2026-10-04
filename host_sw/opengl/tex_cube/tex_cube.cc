#include <glad/gles2.h>

#include <cstdio>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"
#include "texture.h"

static const int WIDTH = 640;
static const int HEIGHT = 480;
static const int NUM_VERTICES = 36;

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
out vec3 vNormal;
out vec2 vTexCoord;
uniform mat4 uMVP;
uniform mat4 uModel;
void main() {
    vNormal = mat3(uModel) * aNormal;
    vTexCoord = aTexCoord;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec3 vNormal;
in vec2 vTexCoord;
out vec4 fragColor;
uniform vec3 uLightDir;
uniform sampler2D uTex;
void main() {
    vec3 norm = normalize(vNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 color = texture(uTex, vTexCoord).xyz;
    vec3 diffuse = diff * color;
    vec3 ambient = 0.3 * color;
    fragColor = vec4(ambient + diffuse, 1.0);
}
)glsl";

// clang-format off
static const float aPos[] = {
  /* FRONT FACE (Z = 0.5) */
  -0.5f, -0.5f,  0.5f,   0.5f,  0.5f,  0.5f,   0.5f, -0.5f,  0.5f,
   0.5f,  0.5f,  0.5f,  -0.5f, -0.5f,  0.5f,  -0.5f,  0.5f,  0.5f,

  /* BACK FACE (Z = -0.5) */
  -0.5f, -0.5f, -0.5f,   0.5f,  0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,
   0.5f,  0.5f, -0.5f,  -0.5f, -0.5f, -0.5f,   0.5f, -0.5f, -0.5f,

  /* TOP FACE (Y = 0.5) */
  -0.5f,  0.5f, -0.5f,   0.5f,  0.5f,  0.5f,  -0.5f,  0.5f,  0.5f,
   0.5f,  0.5f,  0.5f,  -0.5f,  0.5f, -0.5f,   0.5f,  0.5f, -0.5f,

  /* BOTTOM FACE (Y = -0.5) */
  -0.5f, -0.5f, -0.5f,   0.5f, -0.5f,  0.5f,   0.5f, -0.5f, -0.5f,
   0.5f, -0.5f,  0.5f,  -0.5f, -0.5f, -0.5f,  -0.5f, -0.5f,  0.5f,

  /* RIGHT FACE (X = 0.5) */
   0.5f, -0.5f, -0.5f,   0.5f,  0.5f,  0.5f,   0.5f,  0.5f, -0.5f,
   0.5f,  0.5f,  0.5f,   0.5f, -0.5f, -0.5f,   0.5f, -0.5f,  0.5f,

  /* LEFT FACE (X = -0.5) */
  -0.5f, -0.5f, -0.5f,  -0.5f,  0.5f,  0.5f,  -0.5f, -0.5f,  0.5f,
  -0.5f,  0.5f,  0.5f,  -0.5f, -0.5f, -0.5f,  -0.5f,  0.5f, -0.5f,
};

static const float aNormal[] = {
  /* FRONT FACE */
   0.0f,  0.0f,  1.0f,   0.0f,  0.0f,  1.0f,   0.0f,  0.0f,  1.0f,
   0.0f,  0.0f,  1.0f,   0.0f,  0.0f,  1.0f,   0.0f,  0.0f,  1.0f,

  /* BACK FACE */
   0.0f,  0.0f, -1.0f,   0.0f,  0.0f, -1.0f,   0.0f,  0.0f, -1.0f,
   0.0f,  0.0f, -1.0f,   0.0f,  0.0f, -1.0f,   0.0f,  0.0f, -1.0f,

  /* TOP FACE */
   0.0f,  1.0f,  0.0f,   0.0f,  1.0f,  0.0f,   0.0f,  1.0f,  0.0f,
   0.0f,  1.0f,  0.0f,   0.0f,  1.0f,  0.0f,   0.0f,  1.0f,  0.0f,

  /* BOTTOM FACE */
   0.0f, -1.0f,  0.0f,   0.0f, -1.0f,  0.0f,   0.0f, -1.0f,  0.0f,
   0.0f, -1.0f,  0.0f,   0.0f, -1.0f,  0.0f,   0.0f, -1.0f,  0.0f,

  /* RIGHT FACE */
   1.0f,  0.0f,  0.0f,   1.0f,  0.0f,  0.0f,   1.0f,  0.0f,  0.0f,
   1.0f,  0.0f,  0.0f,   1.0f,  0.0f,  0.0f,   1.0f,  0.0f,  0.0f,

  /* LEFT FACE */
  -1.0f,  0.0f,  0.0f,  -1.0f,  0.0f,  0.0f,  -1.0f,  0.0f,  0.0f,
  -1.0f,  0.0f,  0.0f,  -1.0f,  0.0f,  0.0f,  -1.0f,  0.0f,  0.0f,
};

static const float aTexCoord[] = {
  /* FRONT FACE */
  0.0f, 0.0f,   1.0f, 1.0f,   1.0f, 0.0f,
  1.0f, 1.0f,   0.0f, 0.0f,   0.0f, 1.0f,

  /* BACK FACE */
  1.0f, 0.0f,   0.0f, 1.0f,   1.0f, 1.0f,
  0.0f, 1.0f,   1.0f, 0.0f,   0.0f, 0.0f,

  /* TOP FACE */
  0.0f, 1.0f,   1.0f, 0.0f,   0.0f, 0.0f,
  1.0f, 0.0f,   0.0f, 1.0f,   1.0f, 1.0f,

  /* BOTTOM FACE */
  0.0f, 0.0f,   1.0f, 1.0f,   1.0f, 0.0f,
  1.0f, 1.0f,   0.0f, 0.0f,   0.0f, 1.0f,

  /* RIGHT FACE */
  1.0f, 0.0f,   0.0f, 1.0f,   1.0f, 1.0f,
  0.0f, 1.0f,   1.0f, 0.0f,   0.0f, 0.0f,

  /* LEFT FACE */
  0.0f, 0.0f,   1.0f, 1.0f,   1.0f, 0.0f,
  1.0f, 1.0f,   0.0f, 0.0f,   0.0f, 1.0f,
};
// clang-format on

struct Prog {
  GLuint vao;
  GLuint vbo_pos;
  GLuint vbo_normal;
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

  glGenBuffers(1, &p.vbo_normal);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_normal);
  glBufferData(GL_ARRAY_BUFFER, sizeof(aNormal), aNormal, GL_STATIC_DRAW);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(1);

  glGenBuffers(1, &p.vbo_tex);
  glBindBuffer(GL_ARRAY_BUFFER, p.vbo_tex);
  glBufferData(GL_ARRAY_BUFFER, sizeof(aTexCoord), aTexCoord, GL_STATIC_DRAW);
  glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(2);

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
  glDeleteBuffers(1, &p.vbo_normal);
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

  glm::mat4 proj =
      glm::perspective(glm::radians(60.0f), 800.0f / 600.0f, 0.1f, 100.0f);
  glm::mat4 view =
      glm::lookAt(glm::vec3(0, 2, 3), glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
  glm::mat4 model =
      glm::rotate(glm::mat4(1.0f), glm::radians(60.0f), glm::vec3(0, 1, 0));
  model = glm::rotate(model, glm::radians(65.0f), glm::vec3(1, 0, 0));
  glm::mat4 mvp = proj * view * model;
  glm::vec3 light_dir = glm::normalize(glm::vec3(1.5f, 1.0f, 0.5f));

  Prog p;
  init_prog(p);

  shader.use();
  shader.set_mat4("uMVP", mvp);
  shader.set_mat4("uModel", model);
  shader.set_vec3("uLightDir", light_dir);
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
