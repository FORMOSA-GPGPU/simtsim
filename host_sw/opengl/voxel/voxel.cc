#include <glad/gles2.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#ifdef VOXEL_MOTION
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#endif
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>
#include <vector>

#include "gpu_timer.h"
#include "headless.h"
#include "shader.h"

static const int width = 640;
static const int height = 480;
static const int world_width = 24;
static const int world_height = 14;
static const int world_depth = 24;
static const int water_level = 4;
static const std::size_t vertices_per_mesh_part = 1536;

enum class Block : uint8_t {
  air,
  grass,
  dirt,
  stone,
  sand,
  water,
  wood,
  leaves,
};

struct Vertex {
  glm::vec3 position;
  glm::vec3 normal;
  glm::vec3 color;
};

struct Face {
  glm::ivec3 neighbor;
  glm::vec3 normal;
  std::array<glm::vec3, 4> corners;
};

struct MeshPart {
  GLuint vao;
  GLuint vbo;
  GLsizei vertex_count;
};

struct Mesh {
  std::vector<MeshPart> parts;
};

static const char *vs_src = R"glsl(#version 300 es
precision mediump float;
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
out vec3 vNormal;
out vec3 vColor;
out float vDistance;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
    vec4 viewPosition = uView * vec4(aPosition, 1.0);
    vNormal = aNormal;
    vColor = aColor;
    vDistance = length(viewPosition.xyz);
    gl_Position = uProjection * viewPosition;
}
)glsl";

static const char *fs_src = R"glsl(#version 300 es
precision mediump float;
in vec3 vNormal;
in vec3 vColor;
in float vDistance;
out vec4 fragColor;
uniform vec3 uLightDir;
uniform vec3 uSkyColor;
void main() {
    vec3 normal = normalize(vNormal);
    float diffuse = max(dot(normal, normalize(uLightDir)), 0.0);
    float skyLight = 0.5 + 0.5 * max(normal.y, 0.0);
    float lighting = 0.25 + 0.55 * diffuse + 0.20 * skyLight;
    vec3 color = vColor * lighting;
    float fog = clamp((vDistance - 18.0) / 16.0, 0.0, 1.0);
    fragColor = vec4(mix(color, uSkyColor, fog), 1.0);
}
)glsl";

static const std::array<Face, 6> faces = {{
    {glm::ivec3(0, 0, 1),
     glm::vec3(0.0f, 0.0f, 1.0f),
     {glm::vec3(0.0f, 0.0f, 1.0f), glm::vec3(1.0f, 0.0f, 1.0f),
      glm::vec3(1.0f, 1.0f, 1.0f), glm::vec3(0.0f, 1.0f, 1.0f)}},
    {glm::ivec3(0, 0, -1),
     glm::vec3(0.0f, 0.0f, -1.0f),
     {glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 0.0f),
      glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(1.0f, 1.0f, 0.0f)}},
    {glm::ivec3(1, 0, 0),
     glm::vec3(1.0f, 0.0f, 0.0f),
     {glm::vec3(1.0f, 0.0f, 1.0f), glm::vec3(1.0f, 0.0f, 0.0f),
      glm::vec3(1.0f, 1.0f, 0.0f), glm::vec3(1.0f, 1.0f, 1.0f)}},
    {glm::ivec3(-1, 0, 0),
     glm::vec3(-1.0f, 0.0f, 0.0f),
     {glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f),
      glm::vec3(0.0f, 1.0f, 1.0f), glm::vec3(0.0f, 1.0f, 0.0f)}},
    {glm::ivec3(0, 1, 0),
     glm::vec3(0.0f, 1.0f, 0.0f),
     {glm::vec3(0.0f, 1.0f, 1.0f), glm::vec3(1.0f, 1.0f, 1.0f),
      glm::vec3(1.0f, 1.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f)}},
    {glm::ivec3(0, -1, 0),
     glm::vec3(0.0f, -1.0f, 0.0f),
     {glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f),
      glm::vec3(1.0f, 0.0f, 1.0f), glm::vec3(0.0f, 0.0f, 1.0f)}},
}};

static int block_index(int x, int y, int z) {
  return x + world_width * (z + world_depth * y);
}

static bool inside_world(int x, int y, int z) {
  return x >= 0 && x < world_width && y >= 0 && y < world_height && z >= 0 &&
         z < world_depth;
}

static Block get_block(const std::vector<Block> &blocks, int x, int y, int z) {
  if (!inside_world(x, y, z)) {
    return Block::air;
  }
  return blocks[block_index(x, y, z)];
}

static void set_block(std::vector<Block> &blocks, int x, int y, int z,
                      Block block) {
  if (inside_world(x, y, z)) {
    blocks[block_index(x, y, z)] = block;
  }
}

static int terrain_height(int x, int z) {
  float hills = 1.3f * sinf(static_cast<float>(x) * 0.42f) +
                1.1f * cosf(static_cast<float>(z) * 0.37f);
  float detail = 0.7f * sinf(static_cast<float>(x + z) * 0.73f) +
                 0.5f * cosf(static_cast<float>(x - z) * 0.51f);
  return 5 + static_cast<int>(roundf(hills + detail));
}

static void add_tree(std::vector<Block> &blocks, int x, int y, int z,
                     int trunk_height) {
  for (int i = 0; i < trunk_height; ++i) {
    set_block(blocks, x, y + i, z, Block::wood);
  }

  int crown_y = y + trunk_height - 1;
  for (int dy = 0; dy <= 2; ++dy) {
    int radius = dy == 2 ? 1 : 2;
    for (int dz = -radius; dz <= radius; ++dz) {
      for (int dx = -radius; dx <= radius; ++dx) {
        if (abs(dx) + abs(dz) <= radius + 1) {
          set_block(blocks, x + dx, crown_y + dy, z + dz, Block::leaves);
        }
      }
    }
  }
  set_block(blocks, x, crown_y + 3, z, Block::leaves);

  for (int i = 0; i < trunk_height; ++i) {
    set_block(blocks, x, y + i, z, Block::wood);
  }
}

static std::vector<Block> generate_world() {
  std::vector<Block> blocks(world_width * world_height * world_depth,
                            Block::air);

  for (int z = 0; z < world_depth; ++z) {
    for (int x = 0; x < world_width; ++x) {
      int top = terrain_height(x, z);
      for (int y = 0; y <= top; ++y) {
        Block block = Block::stone;
        if (y == top) {
          block = top <= water_level + 1 ? Block::sand : Block::grass;
        } else if (y >= top - 2) {
          block = Block::dirt;
        }
        set_block(blocks, x, y, z, block);
      }
      for (int y = top + 1; y <= water_level; ++y) {
        set_block(blocks, x, y, z, Block::water);
      }
    }
  }

  const std::array<glm::ivec2, 5> tree_positions = {
      glm::ivec2(5, 6), glm::ivec2(9, 16), glm::ivec2(15, 8),
      glm::ivec2(18, 17), glm::ivec2(4, 19)};
  for (std::size_t i = 0; i < tree_positions.size(); ++i) {
    int x = tree_positions[i].x;
    int z = tree_positions[i].y;
    int top = terrain_height(x, z);
    if (top > water_level + 1) {
      add_tree(blocks, x, top + 1, z, 3 + static_cast<int>(i % 2));
    }
  }

  return blocks;
}

static glm::vec3 block_color(Block block, const glm::vec3 &normal) {
  switch (block) {
    case Block::grass:
      if (normal.y > 0.5f) {
        return glm::vec3(0.36f, 0.68f, 0.22f);
      }
      return glm::vec3(0.43f, 0.48f, 0.20f);
    case Block::dirt:
      return glm::vec3(0.47f, 0.30f, 0.16f);
    case Block::stone:
      return glm::vec3(0.48f, 0.50f, 0.49f);
    case Block::sand:
      return glm::vec3(0.79f, 0.72f, 0.48f);
    case Block::water:
      return glm::vec3(0.18f, 0.48f, 0.75f);
    case Block::wood:
      if (fabsf(normal.y) > 0.5f) {
        return glm::vec3(0.50f, 0.34f, 0.17f);
      }
      return glm::vec3(0.38f, 0.24f, 0.11f);
    case Block::leaves:
      return glm::vec3(0.20f, 0.50f, 0.16f);
    case Block::air:
      break;
  }
  return glm::vec3(1.0f);
}

static bool face_is_visible(Block block, Block neighbor) {
  if (neighbor == Block::air) {
    return true;
  }
  return block != Block::water && neighbor == Block::water;
}

static void append_face(std::vector<Vertex> &vertices, const Face &face,
                        const glm::vec3 &origin, Block block) {
  static const std::array<int, 6> indices = {0, 1, 2, 0, 2, 3};
  glm::vec3 color = block_color(block, face.normal);

  for (int index : indices) {
    vertices.push_back({origin + face.corners[index], face.normal, color});
  }
}

static std::vector<Vertex> build_mesh(const std::vector<Block> &blocks) {
  std::vector<Vertex> vertices;
  vertices.reserve(world_width * world_depth * 18);
  glm::vec3 offset(-static_cast<float>(world_width) * 0.5f, 0.0f,
                   -static_cast<float>(world_depth) * 0.5f);

  for (int y = 0; y < world_height; ++y) {
    for (int z = 0; z < world_depth; ++z) {
      for (int x = 0; x < world_width; ++x) {
        Block block = get_block(blocks, x, y, z);
        if (block == Block::air) {
          continue;
        }
        for (const Face &face : faces) {
          Block neighbor = get_block(blocks, x + face.neighbor.x,
                                     y + face.neighbor.y, z + face.neighbor.z);
          if (face_is_visible(block, neighbor)) {
            append_face(
                vertices, face,
                offset + glm::vec3(static_cast<float>(x), static_cast<float>(y),
                                   static_cast<float>(z)),
                block);
          }
        }
      }
    }
  }

  return vertices;
}

static void init_mesh_part(MeshPart &part, const Vertex *vertices,
                           std::size_t vertex_count) {
  part.vertex_count = static_cast<GLsizei>(vertex_count);
  glGenVertexArrays(1, &part.vao);
  glBindVertexArray(part.vao);

  glGenBuffers(1, &part.vbo);
  glBindBuffer(GL_ARRAY_BUFFER, part.vbo);
  glBufferData(GL_ARRAY_BUFFER, vertex_count * sizeof(Vertex), vertices,
               GL_STATIC_DRAW);

  GLsizei stride = sizeof(Vertex);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(Vertex, position)));
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(Vertex, normal)));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride,
                        reinterpret_cast<void *>(offsetof(Vertex, color)));
  glEnableVertexAttribArray(2);

  glBindVertexArray(0);
}

static void init_mesh(Mesh &mesh, const std::vector<Vertex> &vertices) {
  for (std::size_t first = 0; first < vertices.size();
       first += vertices_per_mesh_part) {
    std::size_t count =
        glm::min(vertices_per_mesh_part, vertices.size() - first);
    mesh.parts.push_back({});
    init_mesh_part(mesh.parts.back(), vertices.data() + first, count);
  }
}

static void draw_mesh(const Mesh &mesh) {
  for (const MeshPart &part : mesh.parts) {
    glBindVertexArray(part.vao);
    glDrawArrays(GL_TRIANGLES, 0, part.vertex_count);
    glBindVertexArray(0);
  }
}

static void close_mesh(Mesh &mesh) {
  for (MeshPart &part : mesh.parts) {
    glDeleteBuffers(1, &part.vbo);
    glDeleteVertexArrays(1, &part.vao);
  }
}

#ifdef VOXEL_MOTION
struct MotionOptions {
  int frame_count = 30;
  glm::vec3 start_position = glm::vec3(18.0f, 16.0f, 21.0f);
  glm::vec3 end_position = glm::vec3(11.0f, 14.0f, 13.0f);
  std::string output_dir = "frames";
};

static void print_usage(const char *program) {
  std::cout << "Usage: " << program << " [options]\n\n"
            << "Render numbered images while moving the camera into the voxel "
               "scene and back.\n\n"
            << "Options:\n"
            << "  -o, --output-dir DIR  Output directory (default: frames)\n"
            << "  -n, --frames COUNT    Frames in each direction, including "
               "endpoints (default: 30)\n"
            << "      --start-x X       Initial camera X (default: 18)\n"
            << "      --start-y Y       Initial camera Y (default: 16)\n"
            << "      --start-z Z       Initial camera Z (default: 21)\n"
            << "      --end-x X         Inner camera X (default: 11)\n"
            << "      --end-y Y         Inner camera Y (default: 14)\n"
            << "      --end-z Z         Inner camera Z (default: 13)\n"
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

static bool parse_float(const char *text, float &value) {
  char *end = nullptr;
  errno = 0;
  float parsed = std::strtof(text, &end);
  if (errno != 0 || end == text || *end != '\0' || !std::isfinite(parsed)) {
    return false;
  }

  value = parsed;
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
          !parse_float(value, options.start_position.x)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
    } else if (option == "--start-y") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_float(value, options.start_position.y)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
    } else if (option == "--start-z") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_float(value, options.start_position.z)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
    } else if (option == "--end-x") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_float(value, options.end_position.x)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
    } else if (option == "--end-y") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_float(value, options.end_position.y)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
    } else if (option == "--end-z") {
      if (!read_value(argc, argv, index, option.c_str(), value) ||
          !parse_float(value, options.end_position.z)) {
        std::cerr << option << " requires a number\n";
        return false;
      }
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

  glm::vec3 sky_color(0.47f, 0.72f, 0.90f);
  std::vector<Block> blocks = generate_world();
  std::vector<Vertex> vertices = build_mesh(blocks);

  Headless context(width, height);
  Shader shader = Shader::from_string(vs_src, fs_src);
  Mesh mesh;
  init_mesh(mesh, vertices);

  glm::mat4 projection = glm::perspective(
      glm::radians(42.0f), static_cast<float>(width) / height, 0.1f, 60.0f);

  shader.use();
  shader.set_mat4("uProjection", projection);
  shader.set_vec3("uLightDir", glm::normalize(glm::vec3(0.7f, 1.0f, 0.5f)));
  shader.set_vec3("uSkyColor", sky_color);

  const int total_frames =
      options.frame_count == 1 ? 1 : options.frame_count * 2 - 1;
  for (int frame = 0; frame < total_frames; frame++) {
    const int step = get_motion_step(frame, options.frame_count, total_frames);
    float progress = 0.0f;
    if (options.frame_count > 1) {
      progress = static_cast<float>(step) /
                 static_cast<float>(options.frame_count - 1);
    }
    glm::vec3 camera_position =
        glm::mix(options.start_position, options.end_position, progress);
    glm::mat4 view = glm::lookAt(camera_position, glm::vec3(0.0f, 4.0f, 0.0f),
                                 glm::vec3(0.0f, 1.0f, 0.0f));

    shader.set_mat4("uView", view);
    context.clear(sky_color.r, sky_color.g, sky_color.b);
    draw_mesh(mesh);

    const std::string output_path = get_output_path(options.output_dir, frame);
    if (!context.render_to_image(output_path)) {
      std::cerr << "Unable to write " << output_path << "\n";
      close_mesh(mesh);
      return 1;
    }
  }

  close_mesh(mesh);
  std::cout << "Rendered " << total_frames << " round-trip frames in "
            << options.output_dir << "\n";
  return 0;
}
#else
int main(int argc, char **argv) {
  std::string output_path = argc >= 2 ? argv[1] : "result.png";
  glm::vec3 sky_color(0.47f, 0.72f, 0.90f);
  std::vector<Block> blocks = generate_world();
  std::vector<Vertex> vertices = build_mesh(blocks);

  Headless context(width, height);
  Shader shader = Shader::from_string(vs_src, fs_src);
  Mesh mesh;
  init_mesh(mesh, vertices);

  glm::mat4 view =
      glm::lookAt(glm::vec3(18.0f, 16.0f, 21.0f), glm::vec3(0.0f, 4.0f, 0.0f),
                  glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 projection = glm::perspective(
      glm::radians(42.0f), static_cast<float>(width) / height, 0.1f, 60.0f);

  shader.use();
  shader.set_mat4("uView", view);
  shader.set_mat4("uProjection", projection);
  shader.set_vec3("uLightDir", glm::normalize(glm::vec3(0.7f, 1.0f, 0.5f)));
  shader.set_vec3("uSkyColor", sky_color);

  GpuTimer timer;
  timer.begin();
  context.clear(sky_color.r, sky_color.g, sky_color.b);
  draw_mesh(mesh);
  timer.end();
  context.render_to_image(output_path);

  close_mesh(mesh);
  return 0;
}
#endif
