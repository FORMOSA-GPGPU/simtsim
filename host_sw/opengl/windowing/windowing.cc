#include "windowing.h"

#include <glad/gles2.h>

#include <ctime>
#include <vector>

#include "shader.h"

/* App launcher icon grid layout in scene pixel coordinates */
static constexpr float kIconColumns[] = {50.0f, 190.0f, 330.0f, 470.0f};
static constexpr float kIconRows[] = {70.0f, 210.0f, 350.0f};
static constexpr float kIconSize = 90.0f;
static constexpr int kIconColumnCount = 4;
static constexpr int kIconRowCount = 3;

/* Dialog card dimensions in scene pixel coordinates */
static constexpr float kDialogWidth = 440.0f;
static constexpr float kDialogHeight = 320.0f;

/* Dialog header bar dimensions in scene pixel coordinates */
static constexpr float kHeaderWidth = 440.0f;
static constexpr float kHeaderHeight = 40.0f;

/* Dialog control rects relative to the dialog origin (x, y, w, h) */
static constexpr float kCloseButton[] = {405.0f, 8.0f, 24.0f, 24.0f};
static constexpr float kCancelButton[] = {20.0f, 275.0f, 190.0f, 35.0f};
static constexpr float kOkButton[] = {230.0f, 275.0f, 190.0f, 35.0f};

/* Test whether a scene pixel lies inside a dialog-relative rect */
static bool rect_contains(float px, float py, float origin_x, float origin_y,
                          const float rect[4]) {
  float x = origin_x + rect[0];
  float y = origin_y + rect[1];
  return px >= x && px < x + rect[2] && py >= y && py < y + rect[3];
}

WindowingSystem::WindowingSystem(float window_x, float window_y)
    : window_x(window_x), window_y(window_y) {}

WindowingSystem::~WindowingSystem() {
  /* Cleanup buffers and array objects */
  if (vbo_color != 0) {
    glDeleteBuffers(1, &vbo_color);
  }
  if (vao_color != 0) {
    glDeleteVertexArrays(1, &vao_color);
  }
  if (vbo_tex != 0) {
    glDeleteBuffers(1, &vbo_tex);
  }
  if (vao_tex != 0) {
    glDeleteVertexArrays(1, &vao_tex);
  }
}

void WindowingSystem::init() {
  /* Build the scene vertices */
  build_geometry();

  /* Generate color buffers */
  glGenVertexArrays(1, &vao_color);
  glBindVertexArray(vao_color);

  glGenBuffers(1, &vbo_color);
  glBindBuffer(GL_ARRAY_BUFFER, vbo_color);
  glBufferData(GL_ARRAY_BUFFER, color_vertices.size() * sizeof(ColorVertex),
               color_vertices.data(), GL_STATIC_DRAW);

  /* Set position attribute at layout 0 */
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(ColorVertex),
                        (void *)0);
  glEnableVertexAttribArray(0);

  /* Set color attribute at layout 1 */
  glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(ColorVertex),
                        (void *)(3 * sizeof(float)));
  glEnableVertexAttribArray(1);

  /* Generate texture buffers */
  glGenVertexArrays(1, &vao_tex);
  glBindVertexArray(vao_tex);

  glGenBuffers(1, &vbo_tex);
  glBindBuffer(GL_ARRAY_BUFFER, vbo_tex);
  glBufferData(GL_ARRAY_BUFFER, tex_vertices.size() * sizeof(TexVertex),
               tex_vertices.data(), GL_STATIC_DRAW);

  /* Set position attribute at layout 0 */
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(TexVertex), (void *)0);
  glEnableVertexAttribArray(0);

  /* Set texture coord attribute at layout 1 */
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(TexVertex),
                        (void *)(3 * sizeof(float)));
  glEnableVertexAttribArray(1);

  glBindVertexArray(0);
}

void WindowingSystem::set_window_position(float window_x, float window_y) {
  this->window_x = window_x;
  this->window_y = window_y;
  refresh_buffers();
}

void WindowingSystem::set_highlight(int icon_index) {
  if (icon_index == highlight_icon) {
    return;
  }
  highlight_icon = icon_index;
  refresh_buffers();
}

void WindowingSystem::set_dialog_visible(bool visible) {
  if (visible == dialog_visible) {
    return;
  }
  dialog_visible = visible;
  refresh_buffers();
}

/* Force a geometry rebuild so the status-bar clock re-reads the wall clock */
void WindowingSystem::refresh() { refresh_buffers(); }

/* Rebuild scene geometry and re-upload the vertex buffers */
void WindowingSystem::refresh_buffers() {
  color_vertices.clear();
  tex_vertices.clear();
  build_geometry();

  glBindBuffer(GL_ARRAY_BUFFER, vbo_color);
  glBufferData(GL_ARRAY_BUFFER, color_vertices.size() * sizeof(ColorVertex),
               color_vertices.data(), GL_DYNAMIC_DRAW);

  glBindBuffer(GL_ARRAY_BUFFER, vbo_tex);
  glBufferData(GL_ARRAY_BUFFER, tex_vertices.size() * sizeof(TexVertex),
               tex_vertices.data(), GL_DYNAMIC_DRAW);

  glBindBuffer(GL_ARRAY_BUFFER, 0);
}

/* Return the icon index under a scene pixel position, or -1 if none */
int WindowingSystem::icon_at(float px, float py) const {
  for (int row = 0; row < kIconRowCount; row++) {
    for (int column = 0; column < kIconColumnCount; column++) {
      float x = kIconColumns[column];
      float y = kIconRows[row];
      if (px >= x && px < x + kIconSize && py >= y && py < y + kIconSize) {
        return row * kIconColumnCount + column;
      }
    }
  }
  return -1;
}

/* Report whether a scene pixel position lies on the dialog header bar */
bool WindowingSystem::title_bar_contains(float px, float py) const {
  return dialog_visible && px >= window_x && px < window_x + kHeaderWidth &&
         py >= window_y && py < window_y + kHeaderHeight;
}

/* Report whether a scene pixel position lies anywhere on the dialog card */
bool WindowingSystem::dialog_contains(float px, float py) const {
  return dialog_visible && px >= window_x && px < window_x + kDialogWidth &&
         py >= window_y && py < window_y + kDialogHeight;
}

/* Report whether a scene pixel position lies on a dismiss control
 * (close button, Cancel, or OK) */
bool WindowingSystem::close_button_at(float px, float py) const {
  if (!dialog_visible) {
    return false;
  }
  return rect_contains(px, py, window_x, window_y, kCloseButton) ||
         rect_contains(px, py, window_x, window_y, kCancelButton) ||
         rect_contains(px, py, window_x, window_y, kOkButton);
}

void WindowingSystem::draw(Shader &color_shader, Shader &tex_shader) {
  /* Draw non-indexed color shapes from vertex 0 */
  color_shader.use();
  glBindVertexArray(vao_color);
  glDrawArrays(GL_TRIANGLES, 0, get_color_vertex_count());

  /* Draw non-indexed textured shapes from vertex 0 */
  tex_shader.use();
  glBindVertexArray(vao_tex);
  glDrawArrays(GL_TRIANGLES, 0, get_tex_vertex_count());

  glBindVertexArray(0);
}

int WindowingSystem::get_color_vertex_count() const {
  return static_cast<int>(color_vertices.size());
}

int WindowingSystem::get_tex_vertex_count() const {
  return static_cast<int>(tex_vertices.size());
}

void WindowingSystem::add_color_quad(float x, float y, float w, float h,
                                     float r, float g, float b, float a) {
  /* Convert pixel positions to NDC coordinates */
  float x0 = (x / 320.0f) - 1.0f;
  float y0 = 1.0f - (y / 240.0f);
  float x1 = ((x + w) / 320.0f) - 1.0f;
  float y1 = 1.0f - ((y + h) / 240.0f);

  /* Triangle TL-BL-BR */
  color_vertices.push_back({x0, y0, 0.0f, r, g, b, a});
  color_vertices.push_back({x0, y1, 0.0f, r, g, b, a});
  color_vertices.push_back({x1, y1, 0.0f, r, g, b, a});

  /* Triangle TL-BR-TR */
  color_vertices.push_back({x0, y0, 0.0f, r, g, b, a});
  color_vertices.push_back({x1, y1, 0.0f, r, g, b, a});
  color_vertices.push_back({x1, y0, 0.0f, r, g, b, a});
}

/* Add a quad whose color blends vertically from a top color to a bottom color
 */
void WindowingSystem::add_vgradient_quad(float x, float y, float w, float h,
                                         float r_top, float g_top, float b_top,
                                         float r_bottom, float g_bottom,
                                         float b_bottom, float a) {
  /* Convert pixel positions to NDC coordinates */
  float x0 = (x / 320.0f) - 1.0f;
  float y0 = 1.0f - (y / 240.0f);
  float x1 = ((x + w) / 320.0f) - 1.0f;
  float y1 = 1.0f - ((y + h) / 240.0f);

  /* Triangle TL-BL-BR */
  color_vertices.push_back({x0, y0, 0.0f, r_top, g_top, b_top, a});
  color_vertices.push_back({x0, y1, 0.0f, r_bottom, g_bottom, b_bottom, a});
  color_vertices.push_back({x1, y1, 0.0f, r_bottom, g_bottom, b_bottom, a});

  /* Triangle TL-BR-TR */
  color_vertices.push_back({x0, y0, 0.0f, r_top, g_top, b_top, a});
  color_vertices.push_back({x1, y1, 0.0f, r_bottom, g_bottom, b_bottom, a});
  color_vertices.push_back({x1, y0, 0.0f, r_top, g_top, b_top, a});
}

void WindowingSystem::add_tex_quad(float x, float y, float w, float h,
                                   float u_min, float v_min, float u_max,
                                   float v_max) {
  /* Convert pixel positions to NDC coordinates */
  float x0 = (x / 320.0f) - 1.0f;
  float y0 = 1.0f - (y / 240.0f);
  float x1 = ((x + w) / 320.0f) - 1.0f;
  float y1 = 1.0f - ((y + h) / 240.0f);

  /* Triangle TL-BL-BR */
  tex_vertices.push_back({x0, y0, 0.0f, u_min, v_max});
  tex_vertices.push_back({x0, y1, 0.0f, u_min, v_min});
  tex_vertices.push_back({x1, y1, 0.0f, u_max, v_min});

  /* Triangle TL-BR-TR */
  tex_vertices.push_back({x0, y0, 0.0f, u_min, v_max});
  tex_vertices.push_back({x1, y1, 0.0f, u_max, v_min});
  tex_vertices.push_back({x1, y0, 0.0f, u_max, v_max});
}

const char *WindowingSystem::get_glyph(char character) {
  switch (character) {
    case 'A':
      return "01110"
             "10001"
             "10001"
             "11111"
             "10001"
             "10001"
             "10001";
    case 'C':
      return "01111"
             "10000"
             "10000"
             "10000"
             "10000"
             "10000"
             "01111";
    case 'E':
      return "11111"
             "10000"
             "10000"
             "11110"
             "10000"
             "10000"
             "11111";
    case 'K':
      return "10001"
             "10010"
             "10100"
             "11000"
             "10100"
             "10010"
             "10001";
    case 'L':
      return "10000"
             "10000"
             "10000"
             "10000"
             "10000"
             "10000"
             "11111";
    case 'N':
      return "10001"
             "11001"
             "10101"
             "10011"
             "10001"
             "10001"
             "10001";
    case 'O':
      return "01110"
             "10001"
             "10001"
             "10001"
             "10001"
             "10001"
             "01110";
    case '0':
      return "01110"
             "10001"
             "10011"
             "10101"
             "11001"
             "10001"
             "01110";
    case '1':
      return "00100"
             "01100"
             "00100"
             "00100"
             "00100"
             "00100"
             "01110";
    case '2':
      return "01110"
             "10001"
             "00001"
             "00010"
             "00100"
             "01000"
             "11111";
    case '3':
      return "11111"
             "00010"
             "00100"
             "00010"
             "00001"
             "10001"
             "01110";
    case '4':
      return "00010"
             "00110"
             "01010"
             "10010"
             "11111"
             "00010"
             "00010";
    case '5':
      return "11111"
             "10000"
             "11110"
             "00001"
             "00001"
             "10001"
             "01110";
    case '6':
      return "00110"
             "01000"
             "10000"
             "11110"
             "10001"
             "10001"
             "01110";
    case '7':
      return "11111"
             "00001"
             "00010"
             "00100"
             "01000"
             "01000"
             "01000";
    case '8':
      return "01110"
             "10001"
             "10001"
             "01110"
             "10001"
             "10001"
             "01110";
    case '9':
      return "01110"
             "10001"
             "10001"
             "01111"
             "00001"
             "00010"
             "01100";
    case ':':
      return "00000"
             "00100"
             "00100"
             "00000"
             "00100"
             "00100"
             "00000";
    default:
      return "00000"
             "00000"
             "00000"
             "00000"
             "00000"
             "00000"
             "00000";
  }
}

/* Return the current local wall-clock time as zero-padded HH:MM:SS */
std::string WindowingSystem::current_time_string() {
  std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char buf[16];
  std::strftime(buf, sizeof(buf), "%H:%M:%S", &local);
  return buf;
}

void WindowingSystem::add_text(const std::string &text, float x, float y,
                               float scale, float r, float g, float b,
                               float a) {
  float cursor_x = x;

  for (char character : text) {
    const char *glyph = get_glyph(character);
    for (int row = 0; row < 7; row++) {
      for (int column = 0; column < 5; column++) {
        if (glyph[row * 5 + column] == '1') {
          add_color_quad(cursor_x + column * scale, y + row * scale, scale,
                         scale, r, g, b, a);
        }
      }
    }
    cursor_x += 6.0f * scale;
  }
}

void WindowingSystem::build_geometry() {
  /* Desktop Background: deep indigo fading to a soft violet */
  add_vgradient_quad(0.0f, 30.0f, 640.0f, 450.0f, 0.10f, 0.09f, 0.20f, 0.20f,
                     0.14f, 0.32f, 1.0f);

  /* Top Status Bar Background */
  add_color_quad(0.0f, 0.0f, 640.0f, 30.0f, 0.12f, 0.12f, 0.12f, 1.0f);

  /* Status Bar Bottom Divider */
  add_color_quad(0.0f, 30.0f, 640.0f, 2.0f, 0.30f, 0.30f, 0.30f, 1.0f);

  /* Wifi Icon Bars */
  add_color_quad(550.0f, 18.0f, 4.0f, 4.0f, 0.80f, 0.80f, 0.80f, 1.0f);
  add_color_quad(556.0f, 14.0f, 4.0f, 8.0f, 0.80f, 0.80f, 0.80f, 1.0f);
  add_color_quad(562.0f, 10.0f, 4.0f, 12.0f, 0.80f, 0.80f, 0.80f, 1.0f);
  add_color_quad(568.0f, 6.0f, 4.0f, 16.0f, 0.80f, 0.80f, 0.80f, 1.0f);

  /* Battery Icon Outer Body and Tip */
  add_color_quad(590.0f, 8.0f, 30.0f, 14.0f, 0.80f, 0.80f, 0.80f, 1.0f);
  add_color_quad(592.0f, 10.0f, 26.0f, 10.0f, 0.20f, 0.80f, 0.20f, 1.0f);
  add_color_quad(620.0f, 12.0f, 3.0f, 6.0f, 0.80f, 0.80f, 0.80f, 1.0f);

  /* Status-bar clock: real wall-clock time HH:MM:SS.
   * scale 2 -> 14px tall glyphs, fits the 8..22px clock band; center on x=320
   */
  std::string clock = current_time_string();
  float clock_w = clock.size() * 6.0f * 2.0f;
  add_text(clock, 320.0f - clock_w * 0.5f, 8.0f, 2.0f, 0.80f, 0.80f, 0.80f,
           1.0f);

  /* App Launcher Icons Row 1 */
  /* Icon 1: Chat App with Speech Bubble decoration */
  add_color_quad(50.0f, 70.0f, 90.0f, 90.0f, 0.30f, 0.75f, 0.40f, 1.0f);
  add_color_quad(70.0f, 100.0f, 50.0f, 30.0f, 1.0f, 1.0f, 1.0f, 1.0f);
  add_color_quad(80.0f, 125.0f, 15.0f, 10.0f, 1.0f, 1.0f, 1.0f, 1.0f);

  /* Icon 2: Browser */
  add_color_quad(190.0f, 70.0f, 90.0f, 90.0f, 0.20f, 0.50f, 0.80f, 1.0f);
  add_color_quad(220.0f, 100.0f, 30.0f, 30.0f, 1.0f, 1.0f, 1.0f, 0.60f);

  /* Icon 3: Camera */
  add_color_quad(330.0f, 70.0f, 90.0f, 90.0f, 0.40f, 0.40f, 0.40f, 1.0f);
  add_color_quad(360.0f, 100.0f, 30.0f, 30.0f, 0.15f, 0.15f, 0.15f, 1.0f);
  add_color_quad(370.0f, 110.0f, 10.0f, 10.0f, 0.80f, 0.80f, 0.80f, 1.0f);

  /* Icon 4: Music */
  add_color_quad(470.0f, 70.0f, 90.0f, 90.0f, 0.90f, 0.50f, 0.15f, 1.0f);
  add_color_quad(510.0f, 92.0f, 6.0f, 40.0f, 1.0f, 0.95f, 0.85f, 1.0f);
  add_color_quad(516.0f, 92.0f, 20.0f, 6.0f, 1.0f, 0.95f, 0.85f, 1.0f);
  add_color_quad(530.0f, 96.0f, 6.0f, 30.0f, 1.0f, 0.95f, 0.85f, 1.0f);
  add_color_quad(498.0f, 126.0f, 18.0f, 12.0f, 1.0f, 0.95f, 0.85f, 1.0f);
  add_color_quad(518.0f, 120.0f, 18.0f, 12.0f, 1.0f, 0.95f, 0.85f, 1.0f);

  /* App Launcher Icons Row 2 */
  /* Icon 5: Settings */
  add_color_quad(50.0f, 210.0f, 90.0f, 90.0f, 0.35f, 0.35f, 0.35f, 1.0f);
  add_color_quad(75.0f, 235.0f, 40.0f, 40.0f, 0.75f, 0.75f, 0.75f, 1.0f);
  add_color_quad(84.0f, 244.0f, 22.0f, 22.0f, 0.35f, 0.35f, 0.35f, 1.0f);

  /* Icon 6: Files */
  add_color_quad(190.0f, 210.0f, 90.0f, 90.0f, 0.85f, 0.75f, 0.20f, 1.0f);
  add_color_quad(208.0f, 238.0f, 54.0f, 36.0f, 1.0f, 0.92f, 0.45f, 1.0f);
  add_color_quad(208.0f, 230.0f, 26.0f, 10.0f, 1.0f, 0.92f, 0.45f, 1.0f);

  /* Gallery */
  add_color_quad(330.0f, 210.0f, 90.0f, 90.0f, 0.55f, 0.35f, 0.75f, 1.0f);
  add_color_quad(348.0f, 230.0f, 54.0f, 50.0f, 0.92f, 0.88f, 1.0f, 1.0f);
  add_color_quad(356.0f, 264.0f, 18.0f, 10.0f, 0.35f, 0.60f, 0.45f, 1.0f);
  add_color_quad(370.0f, 254.0f, 24.0f, 20.0f, 0.25f, 0.48f, 0.38f, 1.0f);
  add_color_quad(384.0f, 238.0f, 8.0f, 8.0f, 0.95f, 0.65f, 0.20f, 1.0f);

  /* Game */
  add_color_quad(470.0f, 210.0f, 90.0f, 90.0f, 0.20f, 0.65f, 0.55f, 1.0f);
  add_color_quad(490.0f, 240.0f, 50.0f, 30.0f, 0.92f, 0.96f, 0.95f, 1.0f);
  add_color_quad(500.0f, 250.0f, 16.0f, 4.0f, 0.18f, 0.30f, 0.30f, 1.0f);
  add_color_quad(506.0f, 244.0f, 4.0f, 16.0f, 0.18f, 0.30f, 0.30f, 1.0f);
  add_color_quad(526.0f, 246.0f, 6.0f, 6.0f, 0.85f, 0.30f, 0.30f, 1.0f);
  add_color_quad(532.0f, 256.0f, 6.0f, 6.0f, 0.25f, 0.45f, 0.85f, 1.0f);

  /* App Launcher Icons Row 3 */
  /* Mail */
  add_color_quad(50.0f, 350.0f, 90.0f, 90.0f, 0.80f, 0.30f, 0.28f, 1.0f);
  add_color_quad(68.0f, 375.0f, 54.0f, 40.0f, 1.0f, 0.92f, 0.90f, 1.0f);
  add_color_quad(74.0f, 381.0f, 42.0f, 6.0f, 0.80f, 0.30f, 0.28f, 1.0f);
  add_color_quad(80.0f, 387.0f, 30.0f, 6.0f, 0.80f, 0.30f, 0.28f, 1.0f);
  add_color_quad(86.0f, 393.0f, 18.0f, 6.0f, 0.80f, 0.30f, 0.28f, 1.0f);

  /* Calendar */
  add_color_quad(190.0f, 350.0f, 90.0f, 90.0f, 0.20f, 0.62f, 0.78f, 1.0f);
  add_color_quad(208.0f, 370.0f, 54.0f, 52.0f, 0.95f, 0.97f, 0.98f, 1.0f);
  add_color_quad(208.0f, 370.0f, 54.0f, 13.0f, 0.92f, 0.32f, 0.28f, 1.0f);
  add_color_quad(216.0f, 391.0f, 8.0f, 8.0f, 0.25f, 0.45f, 0.60f, 1.0f);
  add_color_quad(231.0f, 391.0f, 8.0f, 8.0f, 0.25f, 0.45f, 0.60f, 1.0f);
  add_color_quad(246.0f, 391.0f, 8.0f, 8.0f, 0.25f, 0.45f, 0.60f, 1.0f);
  add_color_quad(216.0f, 406.0f, 8.0f, 8.0f, 0.25f, 0.45f, 0.60f, 1.0f);
  add_color_quad(231.0f, 406.0f, 8.0f, 8.0f, 0.25f, 0.45f, 0.60f, 1.0f);

  /* Map */
  add_color_quad(330.0f, 350.0f, 90.0f, 90.0f, 0.88f, 0.58f, 0.30f, 1.0f);
  add_color_quad(350.0f, 370.0f, 16.0f, 50.0f, 0.80f, 0.92f, 0.72f, 1.0f);
  add_color_quad(366.0f, 376.0f, 18.0f, 44.0f, 0.95f, 0.88f, 0.62f, 1.0f);
  add_color_quad(384.0f, 370.0f, 16.0f, 50.0f, 0.70f, 0.86f, 0.68f, 1.0f);
  add_color_quad(372.0f, 388.0f, 6.0f, 18.0f, 0.85f, 0.25f, 0.25f, 1.0f);
  add_color_quad(368.0f, 388.0f, 14.0f, 8.0f, 0.85f, 0.25f, 0.25f, 1.0f);

  /* Terminal */
  add_color_quad(470.0f, 350.0f, 90.0f, 90.0f, 0.22f, 0.25f, 0.30f, 1.0f);
  add_color_quad(486.0f, 370.0f, 58.0f, 50.0f, 0.08f, 0.10f, 0.12f, 1.0f);
  add_color_quad(496.0f, 383.0f, 6.0f, 6.0f, 0.35f, 0.85f, 0.45f, 1.0f);
  add_color_quad(502.0f, 389.0f, 6.0f, 6.0f, 0.35f, 0.85f, 0.45f, 1.0f);
  add_color_quad(496.0f, 395.0f, 6.0f, 6.0f, 0.35f, 0.85f, 0.45f, 1.0f);
  add_color_quad(514.0f, 401.0f, 18.0f, 4.0f, 0.72f, 0.78f, 0.82f, 1.0f);

  /* Hovered icon highlight border.
   * Drawn as four opaque bars rather than a translucent fill: a translucent
   * quad blends twice along the shared diagonal of its two triangles on this
   * rasterizer, leaving a visible seam, whereas opaque bars do not. */
  if (highlight_icon >= 0 &&
      highlight_icon < kIconRowCount * kIconColumnCount) {
    int row = highlight_icon / kIconColumnCount;
    int column = highlight_icon % kIconColumnCount;
    float x = kIconColumns[column];
    float y = kIconRows[row];
    float t = 4.0f;
    add_color_quad(x, y, kIconSize, t, 1.0f, 1.0f, 1.0f, 1.0f);
    add_color_quad(x, y + kIconSize - t, kIconSize, t, 1.0f, 1.0f, 1.0f, 1.0f);
    add_color_quad(x, y, t, kIconSize, 1.0f, 1.0f, 1.0f, 1.0f);
    add_color_quad(x + kIconSize - t, y, t, kIconSize, 1.0f, 1.0f, 1.0f, 1.0f);
  }

  if (!dialog_visible) {
    return;
  }

  /* Modal dimmer overlay: darken the whole screen behind the dialog so the
   * translucent card reads as a focused modal */
  add_color_quad(0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 0.0f, 0.0f, 0.5f);

  /* Card Background panel */
  add_color_quad(window_x, window_y, 440.0f, 320.0f, 0.95f, 0.95f, 0.95f, 0.5f);

  /* Card border segments */
  add_color_quad(window_x, window_y, 440.0f, 1.0f, 0.60f, 0.60f, 0.60f, 1.0f);
  add_color_quad(window_x, window_y + 319.0f, 440.0f, 1.0f, 0.60f, 0.60f, 0.60f,
                 1.0f);
  add_color_quad(window_x, window_y, 1.0f, 320.0f, 0.60f, 0.60f, 0.60f, 1.0f);
  add_color_quad(window_x + 439.0f, window_y, 1.0f, 320.0f, 0.60f, 0.60f, 0.60f,
                 1.0f);

  /* Card header bar */
  add_color_quad(window_x, window_y, 440.0f, 40.0f, 0.12f, 0.24f, 0.40f, 1.0f);

  /* Close Button background */
  add_color_quad(window_x + 405.0f, window_y + 8.0f, 24.0f, 24.0f, 0.85f, 0.20f,
                 0.20f, 1.0f);
  /* Close symbol highlight */
  add_color_quad(window_x + 412.0f, window_y + 15.0f, 10.0f, 10.0f, 1.0f, 1.0f,
                 1.0f, 1.0f);

  /* Cancel Button background */
  add_color_quad(window_x + 20.0f, window_y + 275.0f, 190.0f, 35.0f, 0.75f,
                 0.75f, 0.75f, 1.0f);
  /* Cancel Button Border segments */
  add_color_quad(window_x + 20.0f, window_y + 275.0f, 190.0f, 1.0f, 0.50f,
                 0.50f, 0.50f, 1.0f);
  add_color_quad(window_x + 20.0f, window_y + 309.0f, 190.0f, 1.0f, 0.50f,
                 0.50f, 0.50f, 1.0f);
  add_color_quad(window_x + 20.0f, window_y + 275.0f, 1.0f, 35.0f, 0.50f, 0.50f,
                 0.50f, 1.0f);
  add_color_quad(window_x + 209.0f, window_y + 275.0f, 1.0f, 35.0f, 0.50f,
                 0.50f, 0.50f, 1.0f);
  add_text("CANCEL", window_x + 62.0f, window_y + 282.0f, 3.0f, 0.18f, 0.18f,
           0.18f, 1.0f);

  /* OK Button background */
  add_color_quad(window_x + 230.0f, window_y + 275.0f, 190.0f, 35.0f, 0.20f,
                 0.50f, 0.80f, 1.0f);
  /* OK Button Border segments */
  add_color_quad(window_x + 230.0f, window_y + 275.0f, 190.0f, 1.0f, 0.10f,
                 0.30f, 0.60f, 1.0f);
  add_color_quad(window_x + 230.0f, window_y + 309.0f, 190.0f, 1.0f, 0.10f,
                 0.30f, 0.60f, 1.0f);
  add_color_quad(window_x + 230.0f, window_y + 275.0f, 1.0f, 35.0f, 0.10f,
                 0.30f, 0.60f, 1.0f);
  add_color_quad(window_x + 419.0f, window_y + 275.0f, 1.0f, 35.0f, 0.10f,
                 0.30f, 0.60f, 1.0f);
  add_text("OK", window_x + 309.0f, window_y + 282.0f, 3.0f, 1.0f, 1.0f, 1.0f,
           1.0f);

  /* Main Picture Frame in Card (Textured) */
  add_tex_quad(window_x + 20.0f, window_y + 55.0f, 400.0f, 210.0f, 0.0f, 0.0f,
               1.0f, 1.0f);
}
