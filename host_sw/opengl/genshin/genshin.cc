#include <glad/gles2.h>

#include <cstddef>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>
#include <vector>

#include "body_hair.inc"
#include "body_main.inc"
#include "brow.inc"
#include "effectmesh.inc"
#include "eyestar.inc"
#include "face.inc"
#include "face_eye.inc"
#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"
#include "texture.h"

#ifndef AYAKA_ASSET_DIR
#define AYAKA_ASSET_DIR "."
#endif

static const int WIDTH = 640;
static const int HEIGHT = 480;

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
uniform int uUseTexture;
uniform vec3 uTint;
void main() {
    vec3 norm = normalize(vNormal);
    float diff = max(dot(norm, normalize(uLightDir)), 0.0);
    float lighting = 0.4 + 0.6 * diff;
    vec3 base = uUseTexture != 0 ? texture(uTex, vTexCoord).xyz : uTint;
    fragColor = vec4(base * lighting, 1.0);
}
)glsl";

struct Mesh {
  GLuint vao;
  GLuint vbo;
  GLsizei count;
};

/* Upload one interleaved non-indexed vertex array into a fresh VAO/VBO. */
template <typename V>
static Mesh make_mesh(const V *verts, std::size_t count) {
  Mesh m;
  m.count = static_cast<GLsizei>(count);

  glGenVertexArrays(1, &m.vao);
  glBindVertexArray(m.vao);

  glGenBuffers(1, &m.vbo);
  glBindBuffer(GL_ARRAY_BUFFER, m.vbo);
  glBufferData(GL_ARRAY_BUFFER, count * sizeof(V), verts, GL_STATIC_DRAW);

  const GLsizei stride = sizeof(V);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(V, position)));
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(V, normal)));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(V, texcoord)));
  glEnableVertexAttribArray(2);

  glBindVertexArray(0);
  return m;
}

/* Draw a textured mesh starting from vertex 0 (non-indexed). */
static void draw_textured(const Mesh &m, Shader &shader, Texture &tex) {
  shader.set_int("uUseTexture", 1);
  tex.use(GL_TEXTURE0);
  glBindVertexArray(m.vao);
  glDrawArrays(GL_TRIANGLES, 0, m.count);
  glBindVertexArray(0);
}

/* Draw a flat-tinted mesh starting from vertex 0 (non-indexed). */
static void draw_tinted(const Mesh &m, Shader &shader, const glm::vec3 &tint) {
  shader.set_int("uUseTexture", 0);
  shader.set_vec3("uTint", tint);
  glBindVertexArray(m.vao);
  glDrawArrays(GL_TRIANGLES, 0, m.count);
  glBindVertexArray(0);
}

int main(int argc, char **argv) {
  const std::string output_path = argc >= 2 ? argv[1] : "result.png";
  const std::string asset_dir = AYAKA_ASSET_DIR;
  const std::string prefix = asset_dir + "/Avatar_Girl_Sword_Ayaka_Tex_";

  Headless ctx(WIDTH, HEIGHT);
  Shader shader = Shader::from_string(vs_src, fs_src);

  Texture body_tex(prefix + "Body_Diffuse.png");
  Texture hair_tex(prefix + "Hair_Diffuse.png");
  Texture face_tex(prefix + "Face_Diffuse.png");

  Mesh body = make_mesh(ayaka_body::vertices, ayaka_body::vertex_count);
  Mesh hair = make_mesh(ayaka_hair::vertices, ayaka_hair::vertex_count);
  Mesh face = make_mesh(ayaka_face::vertices, ayaka_face::vertex_count);
  Mesh brow = make_mesh(ayaka_brow::vertices, ayaka_brow::vertex_count);
  Mesh face_eye =
      make_mesh(ayaka_face_eye::vertices, ayaka_face_eye::vertex_count);
  Mesh eyestar =
      make_mesh(ayaka_eyestar::vertices, ayaka_eyestar::vertex_count);
  Mesh effect = make_mesh(ayaka_effect::vertices, ayaka_effect::vertex_count);

  glm::mat4 proj = glm::perspective(
      glm::radians(45.0f),
      static_cast<float>(WIDTH) / static_cast<float>(HEIGHT), 0.05f, 10.0f);
  glm::mat4 view =
      glm::lookAt(glm::vec3(0.0f, 0.95f, 2.4f), glm::vec3(0.0f, 0.85f, 0.0f),
                  glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 model =
      glm::rotate(glm::mat4(1.0f), glm::radians(20.0f), glm::vec3(0, 1, 0));
  glm::mat4 mvp = proj * view * model;
  glm::vec3 light_dir = glm::normalize(glm::vec3(0.5f, 0.6f, 1.0f));

  shader.use();
  shader.set_mat4("uMVP", mvp);
  shader.set_mat4("uModel", model);
  shader.set_vec3("uLightDir", light_dir);
  shader.set_int("uTex", 0);

  GpuTimer timer;
  timer.begin();
  ctx.clear(0.12f, 0.13f, 0.18f);

  draw_textured(body, shader, body_tex);
  draw_textured(hair, shader, hair_tex);
  draw_textured(face, shader, face_tex);
  draw_textured(brow, shader, face_tex);
  draw_textured(face_eye, shader, face_tex);
  draw_textured(eyestar, shader, face_tex);
  draw_tinted(effect, shader, glm::vec3(0.55f, 0.78f, 0.95f));
  timer.end();

  ctx.render_to_image(output_path);
  return 0;
}
