#include <glad/gles2.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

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

struct MotionOptions {
  int frame_count = 30;
  int start_x = 0;
  int start_y = 40;
  int end_x = 200;
  int end_y = 120;
  std::string output_dir = "frames";
  std::string texture_path = WINDOWING_TEXTURE_PATH;
};

static void print_usage(const char *program) {
  std::cout << "Usage: " << program << " [options]\n\n"
            << "Render numbered images of the floating window moving to a "
               "destination and back.\n\n"
            << "Options:\n"
            << "  -o, --output-dir DIR  Output directory (default: frames)\n"
            << "  -n, --frames COUNT    Frames in each direction, including "
               "endpoints (default: 30)\n"
            << "      --start-x X       Initial left coordinate (default: 0)\n"
            << "      --start-y Y       Initial top coordinate (default: 40)\n"
            << "      --end-x X         Final left coordinate (default: 200)\n"
            << "      --end-y Y         Final top coordinate (default: 120)\n"
            << "      --texture PATH    Texture image to render\n"
            << "  -h, --help            Show this help\n";
}

static bool parse_integer(const char *text, int &value) {
  char *end = nullptr;
  errno = 0;
  long parsed = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' ||
      parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    return false;
  }

  value = static_cast<int>(parsed);
  return true;
}

static bool read_value(int argc, char **argv, int &index, const char *option,
                       const char *&value) {
  if (index + 1 >= argc) {
    std::cerr << option << " requires a value\n";
    return false;
  }

  value = argv[++index];
  return true;
}

static bool parse_options(int argc, char **argv, MotionOptions &options) {
  for (int index = 1; index < argc; index++) {
    const std::string option = argv[index];
    const char *value = nullptr;

    if (option == "-h" || option == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (option == "-o" || option == "--output-dir") {
      if (!read_value(argc, argv, index, option.c_str(), value)) {
        return false;
      }
      options.output_dir = value;
    } else if (option == "-n" || option == "--frames") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_integer(value, options.frame_count)) {
        std::cerr << option << " requires an integer\n";
        return false;
      }
    } else if (option == "--start-x") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_integer(value, options.start_x)) {
        std::cerr << option << " requires an integer\n";
        return false;
      }
    } else if (option == "--start-y") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_integer(value, options.start_y)) {
        std::cerr << option << " requires an integer\n";
        return false;
      }
    } else if (option == "--end-x") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_integer(value, options.end_x)) {
        std::cerr << option << " requires an integer\n";
        return false;
      }
    } else if (option == "--end-y") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_integer(value, options.end_y)) {
        std::cerr << option << " requires an integer\n";
        return false;
      }
    } else if (option == "--texture") {
      if (!read_value(argc, argv, index, option.c_str(), value)) {
        return false;
      }
      options.texture_path = value;
    } else {
      std::cerr << "Unknown option: " << option << "\n";
      return false;
    }
  }

  if (options.frame_count < 1) {
    std::cerr << "Frame count must be at least 1\n";
    return false;
  }

  return true;
}

static int get_motion_step(int frame, int frame_count, int total_frames) {
  if (frame_count == 1) {
    return 0;
  }
  if (frame < frame_count) {
    return frame;
  }
  return total_frames - frame - 1;
}

static std::string get_output_path(const std::string &output_dir, int frame) {
  std::ostringstream filename;
  filename << "frame_" << std::setfill('0') << std::setw(4) << frame << ".png";
  return (std::filesystem::path(output_dir) / filename.str()).string();
}

int main(int argc, char **argv) {
  MotionOptions options;
  if (!parse_options(argc, argv, options)) {
    print_usage(argv[0]);
    return 1;
  }

  std::error_code directory_error;
  std::filesystem::create_directories(options.output_dir, directory_error);
  if (directory_error) {
    std::cerr << "Unable to create output directory " << options.output_dir
              << ": " << directory_error.message() << "\n";
    return 1;
  }

  Headless ctx(640, 480);
  Shader color_shader = Shader::from_string(vs_color_src, fs_color_src);
  Shader tex_shader = Shader::from_string(vs_tex_src, fs_tex_src);
  Texture tex(options.texture_path);
  WindowingSystem win_sys(options.start_x, options.start_y);
  win_sys.init();

  tex_shader.use();
  tex_shader.set_int("uTex", 0);
  tex.use(GL_TEXTURE0);

  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  const int total_frames =
      options.frame_count == 1 ? 1 : options.frame_count * 2 - 1;
  for (int frame = 0; frame < total_frames; frame++) {
    const int step = get_motion_step(frame, options.frame_count, total_frames);
    int window_x = options.start_x;
    int window_y = options.start_y;
    if (options.frame_count > 1) {
      window_x +=
          (options.end_x - options.start_x) * step / (options.frame_count - 1);
      window_y +=
          (options.end_y - options.start_y) * step / (options.frame_count - 1);
    }

    win_sys.set_window_position(window_x, window_y);
    ctx.clear(0.0f, 0.0f, 0.0f);
    win_sys.draw(color_shader, tex_shader);

    const std::string output_path = get_output_path(options.output_dir, frame);
    if (!ctx.render_to_image(output_path)) {
      std::cerr << "Unable to write " << output_path << "\n";
      return 1;
    }
  }

  std::cout << "Rendered " << total_frames << " round-trip frames in "
            << options.output_dir << "\n";
  return 0;
}
