#include <glad/gles2.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"
#include "headless.h"
#include "shader.h"

static const char *pulsar_vs = R"glsl(#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 vertex_color;
uniform mat4 ModelViewProjectionMatrix;
out vec4 color;
void main() {
    color = vertex_color;
    gl_Position = ModelViewProjectionMatrix * vec4(position, 1.0);
}
)glsl";

static const char *pulsar_fs = R"glsl(#version 300 es
precision highp float;
in vec4 color;
out vec4 frag_color;
void main() {
    frag_color = color;
}
)glsl";

static Mesh make_pulsar_quad() {
  const std::vector<float> positions = {
      -1.0f, -1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 1.0f, 1.0f,  0.0f,
      -1.0f, -1.0f, 0.0f, 1.0f,  1.0f, 0.0f, 1.0f, -1.0f, 0.0f,
  };
  const std::vector<float> colors = {
      1.0f, 0.0f, 0.0f, 0.4f, 0.0f, 1.0f, 0.0f, 0.4f, 0.0f, 0.0f, 1.0f, 0.4f,
      1.0f, 0.0f, 0.0f, 0.4f, 0.0f, 0.0f, 1.0f, 0.4f, 1.0f, 1.0f, 1.0f, 1.0f,
  };
  return make_mesh({positions, colors}, {3, 4});
}

static void render() {
  Shader shader = Shader::from_string(pulsar_vs, pulsar_fs);
  Mesh mesh = make_pulsar_quad();
  const double elapsed_time = 1.0;
  glm::vec3 scale(std::cos(elapsed_time / 3.60) * 10.0,
                  std::sin(elapsed_time / 3.60) * 10.0, 1.0);
  double integral;
  float x_speed = static_cast<float>(std::modf(M_PI, &integral) * 5.0);
  float y_speed = static_cast<float>(std::modf(M_E, &integral) * 5.0);
  glm::mat4 model_view(1.0f);
  model_view = glm::scale(model_view, scale);
  model_view = glm::translate(model_view, glm::vec3(0.0f, 0.0f, -10.0f));
  model_view = glm::rotate(model_view, glm::radians(x_speed * 60.0f),
                           glm::vec3(1.0f, 0.0f, 0.0f));
  model_view = glm::rotate(model_view, glm::radians(y_speed * 60.0f),
                           glm::vec3(0.0f, 1.0f, 0.0f));

  glDisable(GL_CULL_FACE);
  glEnable(GL_BLEND);
  glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
  shader.set_mat4("ModelViewProjectionMatrix",
                  projection_matrix(1.0f, 1024.0f) * model_view);
  draw_mesh(mesh);
  glDisable(GL_BLEND);
  destroy_mesh(mesh);
}

int main(int argc, char **argv) {
  if (argc > 2) {
    std::fprintf(stderr, "Usage: %s [output.png]\n", argv[0]);
    return 1;
  }

  try {
    std::string output_path = argc == 2 ? argv[1] : "pulsar.png";
    Headless context(glmark2_width, glmark2_height);
    context.clear(0.0f, 0.0f, 0.0f);
    render();
    if (!context.render_to_image(output_path)) {
      throw std::runtime_error("Failed to write image: " + output_path);
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "glmark2_pulsar: %s\n", error.what());
    return 1;
  }

  return 0;
}
