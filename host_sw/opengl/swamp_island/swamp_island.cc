#include <glad/gles2.h>

#include <cstddef>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "model.inc"
#include "shader.h"

static const int WIDTH = 640;
static const int HEIGHT = 480;

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in vec4 aColor;
out vec3 vNormal;
out vec4 vColor;
out float vDistance;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vec4 viewPos = uView * worldPos;
    vNormal = mat3(uModel) * aNormal;
    vColor = aColor;
    vDistance = length(viewPos.xyz);
    gl_Position = uProjection * viewPos;
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec3 vNormal;
in vec4 vColor;
in float vDistance;
out vec4 fragColor;
uniform vec3 uLightDir;
uniform vec3 uSkyColor;
void main() {
    vec3 normal = normalize(vNormal);
    float diffuse = max(dot(normal, normalize(uLightDir)), 0.0);
    float skyLight = 0.5 + 0.5 * max(normal.y, 0.0);
    float lighting = 0.25 + 0.55 * diffuse + 0.20 * skyLight;
    vec3 color = vColor.rgb * lighting;
    float fog = clamp((vDistance - 5.0) / 5.0, 0.0, 1.0);
    fragColor = vec4(mix(color, uSkyColor, fog), 1.0);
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
  glBufferData(GL_ARRAY_BUFFER, sizeof(swamp_island::vertices),
               swamp_island::vertices, GL_STATIC_DRAW);

  const GLsizei stride = sizeof(swamp_island::Vertex);
  glVertexAttribPointer(
      0, 3, GL_FLOAT, GL_FALSE, stride,
      reinterpret_cast<void *>(offsetof(swamp_island::Vertex, position)));
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(
      1, 3, GL_FLOAT, GL_FALSE, stride,
      reinterpret_cast<void *>(offsetof(swamp_island::Vertex, normal)));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(
      2, 2, GL_FLOAT, GL_FALSE, stride,
      reinterpret_cast<void *>(offsetof(swamp_island::Vertex, texcoord)));
  glEnableVertexAttribArray(2);
  glVertexAttribPointer(
      3, 4, GL_FLOAT, GL_FALSE, stride,
      reinterpret_cast<void *>(offsetof(swamp_island::Vertex, color)));
  glEnableVertexAttribArray(3);

  glBindVertexArray(0);
}

static void draw(const Prog &p, Shader &shader) {
  shader.use();
  glBindVertexArray(p.vao);
  glDrawArrays(GL_TRIANGLES, 0,
               static_cast<GLsizei>(swamp_island::vertex_count));
  glBindVertexArray(0);
}

static void close_prog(Prog &p) {
  glDeleteBuffers(1, &p.vbo);
  glDeleteVertexArrays(1, &p.vao);
}

int main(int argc, char **argv) {
  const std::string output_path = argc >= 2 ? argv[1] : "result.png";
  const glm::vec3 sky_color(0.48f, 0.72f, 0.88f);

  Headless ctx(WIDTH, HEIGHT);
  Shader shader = Shader::from_string(vs_src, fs_src);

  glm::mat4 model(1.0f);
  glm::mat4 view =
      glm::lookAt(glm::vec3(4.2f, 2.8f, 4.8f), glm::vec3(-0.2f, 0.1f, -0.2f),
                  glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 projection = glm::perspective(
      glm::radians(35.0f),
      static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), 0.1f, 20.0f);

  Prog p;
  init_prog(p);

  shader.use();
  shader.set_mat4("uModel", model);
  shader.set_mat4("uView", view);
  shader.set_mat4("uProjection", projection);
  shader.set_vec3("uLightDir", glm::normalize(glm::vec3(0.8f, 1.0f, 0.6f)));
  shader.set_vec3("uSkyColor", sky_color);

  GpuTimer timer;
  timer.begin();
  ctx.clear(sky_color.r, sky_color.g, sky_color.b);
  draw(p, shader);
  timer.end();
  ctx.render_to_image(output_path);

  close_prog(p);
  return 0;
}
