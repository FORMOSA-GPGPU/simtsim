#pragma once

#include <glad/gles2.h>

#include <string>
#include <vector>

/* Struct for vertex data of colored shapes */
struct ColorVertex {
  float x;
  float y;
  float z;
  float r;
  float g;
  float b;
  float a;
};

/* Struct for vertex data of textured shapes */
struct TexVertex {
  float x;
  float y;
  float z;
  float u;
  float v;
};

class Shader;

/* Manages rendering of the windowing system scene */
class WindowingSystem {
 public:
  WindowingSystem(float window_x = 100.0f, float window_y = 90.0f);
  ~WindowingSystem();

  void init();
  void set_window_position(float window_x, float window_y);
  void set_highlight(int icon_index);
  void set_dialog_visible(bool visible);
  void refresh();
  int icon_at(float px, float py) const;
  bool title_bar_contains(float px, float py) const;
  bool dialog_contains(float px, float py) const;
  bool close_button_at(float px, float py) const;
  void draw(Shader &color_shader, Shader &tex_shader);
  int get_color_vertex_count() const;
  int get_tex_vertex_count() const;

 private:
  void build_geometry();
  void refresh_buffers();
  void add_color_quad(float x, float y, float w, float h, float r, float g,
                      float b, float a);
  void add_vgradient_quad(float x, float y, float w, float h, float r_top,
                          float g_top, float b_top, float r_bottom,
                          float g_bottom, float b_bottom, float a);
  void add_tex_quad(float x, float y, float w, float h, float u_min,
                    float v_min, float u_max, float v_max);
  void add_text(const std::string &text, float x, float y, float scale, float r,
                float g, float b, float a);
  static const char *get_glyph(char character);
  static std::string current_time_string();

  GLuint vao_color = 0;
  GLuint vbo_color = 0;
  GLuint vao_tex = 0;
  GLuint vbo_tex = 0;

  float window_x;
  float window_y;
  int highlight_icon = -1;
  bool dialog_visible = true;

  std::vector<ColorVertex> color_vertices;
  std::vector<TexVertex> tex_vertices;
};
