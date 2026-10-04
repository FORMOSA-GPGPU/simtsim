#include <glad/gles2.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"
#include "texture.h"
#include "windowing.h"

#ifndef WINDOWING_TEXTURE_PATH
#define WINDOWING_TEXTURE_PATH "landscape.png"
#endif

static const char *vs_color_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
out vec4 vColor;
void main() {
    gl_Position = vec4(aPos, 1.0);
    vColor = aColor;
}
)glsl";

static const char *fs_color_src = R"glsl(#version 300 es
precision mediump float;
in vec4 vColor;
out vec4 fragColor;
void main() {
    fragColor = vColor;
}
)glsl";

static const char *vs_tex_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aTexCoord;
out vec2 vTexCoord;
void main() {
    gl_Position = vec4(aPos, 1.0);
    vTexCoord = aTexCoord;
}
)glsl";

static const char *fs_tex_src = R"glsl(#version 300 es
precision mediump float;
in vec2 vTexCoord;
out vec4 fragColor;
uniform sampler2D uTex;
void main() {
    fragColor = texture(uTex, vTexCoord);
}
)glsl";

static bool parse_number(const char *text, float &value) {
  char *end = nullptr;
  errno = 0;
  value = std::strtof(text, &end);
  return errno == 0 && end != text && *end == '\0' && std::isfinite(value);
}

int main(int argc, char **argv) {
  float window_x = 100.0f;
  float window_y = 90.0f;
  int path_arg = 1;

  if (argc >= 3) {
    float parsed_x = 0.0f;
    float parsed_y = 0.0f;
    if (parse_number(argv[1], parsed_x) && parse_number(argv[2], parsed_y)) {
      window_x = parsed_x;
      window_y = parsed_y;
      path_arg = 3;
    }
  }

  const std::string texture_path =
      argc > path_arg ? argv[path_arg] : WINDOWING_TEXTURE_PATH;
  const std::string output_path =
      argc > path_arg + 1 ? argv[path_arg + 1] : "result.png";

  Headless ctx(640, 480);
  Shader color_shader = Shader::from_string(vs_color_src, fs_color_src);
  Shader tex_shader = Shader::from_string(vs_tex_src, fs_tex_src);
  Texture tex(texture_path);

  WindowingSystem win_sys(window_x, window_y);
  win_sys.init();

  tex_shader.use();
  tex_shader.set_int("uTex", 0);
  tex.use(GL_TEXTURE0);

  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  GpuTimer timer;
  timer.begin();
  ctx.clear(0.0f, 0.0f, 0.0f);
  win_sys.draw(color_shader, tex_shader);
  timer.end();
  ctx.render_to_image(output_path);

  return 0;
}
