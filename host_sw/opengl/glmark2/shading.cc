#include <glad/gles2.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>
#include <string>

#include "cat_model.h"
#include "common.h"
#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"

static const char *shading_vs = R"glsl(#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 ModelViewProjectionMatrix;
uniform mat4 NormalMatrix;
out vec4 color;
void main() {
    vec3 light_source_position = vec3(20.0, 20.0, 10.0);
    vec4 material_diffuse = vec4(0.0, 0.0, 1.0, 1.0);
    vec3 n = normalize(vec3(NormalMatrix * vec4(normal, 1.0)));
    vec3 l = normalize(light_source_position);
    float diffuse = max(dot(n, l), 0.0);
    color = vec4(diffuse * material_diffuse.rgb, material_diffuse.a);
    gl_Position = ModelViewProjectionMatrix * vec4(position, 1.0);
}
)glsl";

static const char *gouraud_fs = R"glsl(#version 300 es
precision highp float;
in vec4 color;
out vec4 frag_color;
void main() {
    frag_color = color;
}
)glsl";

static const char *fragment_lighting_vs = R"glsl(#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 ModelViewProjectionMatrix;
uniform mat4 NormalMatrix;
out vec3 vertex_normal;
void main() {
    vertex_normal = normalize(vec3(NormalMatrix * vec4(normal, 1.0)));
    gl_Position = ModelViewProjectionMatrix * vec4(position, 1.0);
}
)glsl";

static const char *blinn_phong_fs = R"glsl(#version 300 es
precision highp float;
in vec3 vertex_normal;
out vec4 frag_color;
void main() {
    const vec3 light_direction = vec3(0.6666667, 0.6666667, 0.3333333);
    const vec3 half_vector = vec3(0.4082483, 0.4082483, 0.8164966);
    const vec4 light_ambient = vec4(0.1, 0.1, 0.1, 1.0);
    const vec4 light_diffuse = vec4(0.8, 0.8, 0.8, 1.0);
    const vec4 light_specular = vec4(0.8, 0.8, 0.8, 1.0);
    const vec4 material_ambient = vec4(1.0, 1.0, 1.0, 1.0);
    const vec4 material_diffuse = vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 material_specular = vec4(1.0, 1.0, 1.0, 1.0);
    const float material_shininess = 100.0;
    vec3 normal = normalize(vertex_normal);
    vec4 diffuse = material_diffuse * light_diffuse *
                   max(dot(normal, light_direction), 0.0);
    vec4 ambient = material_ambient * light_ambient;
    vec4 specular = material_specular * light_specular *
                    pow(max(dot(normal, half_vector), 0.0),
                        material_shininess);
    frag_color = vec4((ambient + specular + diffuse).xyz, 1.0);
}
)glsl";

static const char *position_lighting_vs = R"glsl(#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 ModelViewProjectionMatrix;
uniform mat4 NormalMatrix;
uniform mat4 ModelViewMatrix;
out vec3 vertex_normal;
out vec4 vertex_position;
void main() {
    vec4 current_position = vec4(position, 1.0);
    vertex_normal = normalize(vec3(NormalMatrix * vec4(normal, 1.0)));
    vertex_position = ModelViewMatrix * current_position;
    gl_Position = ModelViewProjectionMatrix * current_position;
}
)glsl";

static const char *phong_fs = R"glsl(#version 300 es
precision highp float;
in vec3 vertex_normal;
in vec4 vertex_position;
out vec4 frag_color;
void main() {
    const vec4 light_position = vec4(0.0, 1.0, 0.0, 1.0);
    const vec4 light_diffuse = vec4(0.8, 0.8, 0.8, 1.0);
    const vec4 light_ambient = vec4(0.1, 0.1, 0.1, 1.0);
    const vec4 light_specular = vec4(0.8, 0.8, 0.8, 1.0);
    const vec4 material_ambient = vec4(0.2, 0.2, 0.2, 1.0);
    const vec4 material_diffuse = vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 material_specular = vec4(1.0, 1.0, 1.0, 1.0);
    const float material_shininess = 100.0;
    vec3 eye_direction = normalize(-vertex_position.xyz);
    vec3 light_direction =
        normalize(light_position.xyz / light_position.w -
                  vertex_position.xyz / vertex_position.w);
    vec3 normal = normalize(vertex_normal);
    vec3 reflection = reflect(-light_direction, normal);
    float specular_term =
        pow(max(0.0, dot(reflection, eye_direction)), material_shininess);
    float diffuse_term = max(0.0, dot(normal, light_direction));
    vec4 specular = light_specular * material_specular;
    vec4 ambient = light_ambient * material_ambient;
    vec4 diffuse = light_diffuse * material_diffuse;
    frag_color =
        specular * specular_term + ambient + diffuse * diffuse_term;
}
)glsl";

static const char *cel_fs = R"glsl(#version 300 es
precision highp float;
in vec3 vertex_normal;
in vec4 vertex_position;
out vec4 frag_color;
void main() {
    const vec4 outline_color = vec4(0.0, 0.0, 0.0, 1.0);
    const vec2 outline_thickness = vec2(0.1, 0.4);
    const vec4 base_color = vec4(0.0, 0.3, 0.0, 1.0);
    const vec4 light_color = vec4(1.0, 1.0, 1.0, 1.0);
    const vec4 light_position = vec4(4.0, 3.0, 1.0, 1.0);
    const vec4 diffuse_color = vec4(0.0, 0.6, 0.0, 1.0);
    const vec4 specular_color = vec4(1.0, 1.0, 1.0, 0.7);
    const float diffuse_threshold = 0.1;
    const float specular_threshold = 0.5;
    const float shininess = 10.0;
    vec4 color = base_color;
    vec3 vertex_light = light_position.xyz - vertex_position.xyz;
    vec3 normal = normalize(vertex_normal);
    vec3 light_direction = normalize(vertex_light);
    float normal_dot_light = dot(normal, light_direction);
    float max_normal_dot_light = max(normal_dot_light, 0.0);
    float attenuation = length(light_position) / length(vertex_light);
    if (attenuation * max_normal_dot_light >= diffuse_threshold) {
        color = light_color * diffuse_color;
    }
    vec3 view_direction = normalize(-vertex_position.xyz);
    if (dot(view_direction, normal) <
        mix(outline_thickness.x, outline_thickness.y,
            max_normal_dot_light)) {
        color = light_color * outline_color;
    }
    vec3 reflection = reflect(-light_direction, normal);
    float specular_intensity =
        pow(max(0.0, dot(reflection, view_direction)), shininess);
    if (normal_dot_light > 0.0 &&
        attenuation * specular_intensity > specular_threshold) {
        color = specular_color.a * light_color * specular_color +
                (1.0 - specular_color.a) * color;
    }
    frag_color = vec4(color.xyz, 1.0);
}
)glsl";

static bool is_shading_mode(const std::string &mode) {
  return mode == "gouraud" || mode == "blinn" || mode == "phong" ||
         mode == "cel";
}

static void select_shaders(const std::string &mode, const char **vertex_shader,
                           const char **fragment_shader) {
  if (mode == "gouraud") {
    *vertex_shader = shading_vs;
    *fragment_shader = gouraud_fs;
  } else if (mode == "blinn") {
    *vertex_shader = fragment_lighting_vs;
    *fragment_shader = blinn_phong_fs;
  } else if (mode == "phong") {
    *vertex_shader = position_lighting_vs;
    *fragment_shader = phong_fs;
  } else {
    *vertex_shader = position_lighting_vs;
    *fragment_shader = cel_fs;
  }
}

static void render(const std::string &mode, Headless &context,
                   GpuTimer &timer) {
  const char *vertex_shader;
  const char *fragment_shader;
  select_shaders(mode, &vertex_shader, &fragment_shader);
  Shader shader = Shader::from_string(vertex_shader, fragment_shader);
  CatModel model = load_cat_model(GLMARK2_CAT_MODEL_PATH);
  Mesh mesh = make_mesh({model.positions, model.normals}, {3, 3});
  glm::vec3 center = (model.max_position + model.min_position) / 2.0f;
  float diameter = glm::length(model.max_position - model.min_position);
  float radius = diameter / 2.0f;
  float fovy = 2.0f * std::atan(radius / (2.0f + radius));
  glm::mat4 projection =
      glm::perspective(fovy, static_cast<float>(glmark2_width) / glmark2_height,
                       2.0f, 2.0f + diameter);
  glm::mat4 model_view = glm::translate(
      glm::mat4(1.0f),
      glm::vec3(-center.x, -center.y, -(center.z + 2.0f + radius)));
  glm::mat4 normal_matrix = glm::transpose(glm::inverse(model_view));
  shader.use();
  shader.set_mat4("ModelViewProjectionMatrix", projection * model_view);
  shader.set_mat4("NormalMatrix", normal_matrix);
  if (mode == "phong" || mode == "cel") {
    shader.set_mat4("ModelViewMatrix", model_view);
  }

  /* Warmup draw so one-time shader compilation and buffer upload costs are not
   * charged to the timer; only the steady-state draw is measured. Skip it on
   * the simulator, whose per-stage timings are modeled compute with no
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
  if (argc > 3) {
    std::fprintf(stderr, "Usage: %s [gouraud|blinn|phong|cel] [output.png]\n",
                 argv[0]);
    return 1;
  }

  try {
    std::string mode = argc >= 2 ? argv[1] : "gouraud";
    if (!is_shading_mode(mode)) {
      throw std::runtime_error("Unsupported shading mode: " + mode);
    }
    std::string output_path = argc == 3 ? argv[2] : "shading.png";
    Headless context(glmark2_width, glmark2_height);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    GpuTimer timer;
    render(mode, context, timer);
    if (!context.render_to_image(output_path)) {
      throw std::runtime_error("Failed to write image: " + output_path);
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "glmark2_shading: %s\n", error.what());
    return 1;
  }

  return 0;
}
