#include "texture.h"

#include <glad/gles2.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>
#include <string>

#include "common.h"
#include "cube_model.h"
#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"

static const char *texture_vs = R"glsl(#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texcoord;
uniform mat4 ModelViewProjectionMatrix;
uniform mat4 NormalMatrix;
out vec4 color;
out vec2 texture_coord;
void main() {
    const vec3 light_source_position = vec3(20.0, 20.0, 10.0);
    vec3 n = normalize(vec3(NormalMatrix * vec4(normal, 1.0)));
    vec3 l = normalize(light_source_position);
    float diffuse = max(dot(n, l), 0.0);
    color = vec4(vec3(diffuse), 1.0);
    texture_coord = texcoord;
    gl_Position = ModelViewProjectionMatrix * vec4(position, 1.0);
}
)glsl";

static const char *texture_fs = R"glsl(#version 300 es
precision highp float;
uniform sampler2D MaterialTexture0;
in vec4 color;
in vec2 texture_coord;
out vec4 frag_color;
void main() {
    frag_color = texture(MaterialTexture0, texture_coord) * color;
}
)glsl";

static void render(Headless &context, GpuTimer &timer) {
  Shader shader = Shader::from_string(texture_vs, texture_fs);
  CubeModel model = load_cube_model(GLMARK2_CUBE_MODEL_PATH);
  Mesh mesh =
      make_mesh({model.positions, model.normals, model.texcoords}, {3, 3, 2});
  Texture texture(GLMARK2_CRATE_TEXTURE_PATH);

  glm::vec3 center = (model.max_position + model.min_position) / 2.0f;
  float diameter = glm::length(model.max_position - model.min_position);
  float radius = diameter / 2.0f;
  float fovy = 2.0f * std::atan(radius / (2.0f + radius));
  glm::mat4 projection =
      glm::perspective(fovy, static_cast<float>(glmark2_width) / glmark2_height,
                       2.0f, 2.0f + diameter);
  glm::mat4 model_view = glm::translate(
      glm::mat4(1.0f),
      glm::vec3(-center.x, -center.y, -(center.z + 2.5f + radius)));
  model_view =
      glm::rotate(model_view, glm::radians(36.0f), glm::vec3(1.0f, 0.0f, 0.0f));
  model_view =
      glm::rotate(model_view, glm::radians(36.0f), glm::vec3(0.0f, 1.0f, 0.0f));
  model_view =
      glm::rotate(model_view, glm::radians(36.0f), glm::vec3(0.0f, 0.0f, 1.0f));
  glm::mat4 normal_matrix = glm::transpose(glm::inverse(model_view));

  shader.use();
  shader.set_mat4("ModelViewProjectionMatrix", projection * model_view);
  shader.set_mat4("NormalMatrix", normal_matrix);
  shader.set_int("MaterialTexture0", 0);
  texture.use(GL_TEXTURE0);

  /* Warmup draw so one-time shader compilation and texture/buffer upload costs
   * are not charged to the timer; only the steady-state draw is measured. Skip
   * it on the simulator, whose per-stage timings are modeled compute with no
   * cold-start cost; a second draw there would just double the summed stages.
   */
  if (timer.gpu_supported()) {
    context.clear(0.0f, 0.0f, 0.0f);
    draw_mesh(mesh);
    glFinish();
  }

  timer.begin();
  context.clear(0.0f, 0.0f, 0.0f);
  draw_mesh(mesh);
  timer.end();
  destroy_mesh(mesh);
}

int main(int argc, char **argv) {
  if (argc > 2) {
    std::fprintf(stderr, "Usage: %s [output.png]\n", argv[0]);
    return 1;
  }

  try {
    std::string output_path = argc == 2 ? argv[1] : "texture.png";
    Headless context(glmark2_width, glmark2_height);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    GpuTimer timer;
    render(context, timer);
    if (!context.render_to_image(output_path)) {
      throw std::runtime_error("Failed to write image: " + output_path);
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "glmark2_texture: %s\n", error.what());
    return 1;
  }

  return 0;
}
