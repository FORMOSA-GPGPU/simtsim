#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <glad/gles2.h>
#include <sys/select.h>

#include <algorithm>
#include <ctime>
#include <string>

#include "shader.h"
#include "texture.h"
#include "windowing.h"
#include "x11_context.h"

#ifndef WINDOWING_TEXTURE_PATH
#define WINDOWING_TEXTURE_PATH "landscape.png"
#endif

static const int kScreenWidth = 640;
static const int kScreenHeight = 480;

/* Dialog dimensions, used to clamp the draggable window on screen */
static const float kDialogWidth = 440.0f;
static const float kDialogHeight = 320.0f;

/* Gallery (image) icon: row 2, column 3 of the 4-wide grid */
static const int kImageIconIndex = 6;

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

int main(int argc, char **argv) {
  const std::string texture_path = argc > 1 ? argv[1] : WINDOWING_TEXTURE_PATH;

  X11Context ctx(kScreenWidth, kScreenHeight, "GPUSim Device Screen");
  Shader color_shader = Shader::from_string(vs_color_src, fs_color_src);
  Shader tex_shader = Shader::from_string(vs_tex_src, fs_tex_src);
  Texture tex(texture_path);

  float window_x = 100.0f;
  float window_y = 90.0f;
  WindowingSystem win_sys(window_x, window_y);
  win_sys.init();

  tex_shader.use();
  tex_shader.set_int("uTex", 0);
  tex.use(GL_TEXTURE0);

  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

  Display *dpy = ctx.display();

  bool running = true;
  bool need_redraw = true;
  bool dragging = false;
  float drag_offset_x = 0.0f;
  float drag_offset_y = 0.0f;

  int xfd = ConnectionNumber(dpy);
  std::time_t last_second = 0;

  while (running) {
    /* Block until an event arrives or the 1s timeout fires, so the clock
     * still advances while the user is idle */
    if (!XPending(dpy)) {
      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(xfd, &fds);
      struct timeval tv{1, 0};
      select(xfd + 1, &fds, nullptr, nullptr, &tv);
    }

    /* Drain all queued events */
    while (running && XPending(dpy)) {
      XEvent event;
      XNextEvent(dpy, &event);
      switch (event.type) {
        case Expose:
        case ConfigureNotify: {
          need_redraw = true;
          break;
        }
        case ButtonPress: {
          if (event.xbutton.button == Button1) {
            if (win_sys.close_button_at(event.xbutton.x, event.xbutton.y)) {
              /* OK, Cancel, or close control dismisses the dialog */
              win_sys.set_dialog_visible(false);
              need_redraw = true;
            } else if (win_sys.title_bar_contains(event.xbutton.x,
                                                  event.xbutton.y)) {
              dragging = true;
              drag_offset_x = event.xbutton.x - window_x;
              drag_offset_y = event.xbutton.y - window_y;
            } else if (win_sys.icon_at(event.xbutton.x, event.xbutton.y) ==
                       kImageIconIndex) {
              /* Clicking the gallery icon reopens the dialog */
              win_sys.set_dialog_visible(true);
              win_sys.set_highlight(-1);
              need_redraw = true;
            }
          }
          break;
        }
        case ButtonRelease: {
          if (event.xbutton.button == Button1) {
            dragging = false;
          }
          break;
        }
        case MotionNotify: {
          if (dragging) {
            window_x = event.xmotion.x - drag_offset_x;
            window_y = event.xmotion.y - drag_offset_y;
            window_x = std::clamp(window_x, 0.0f, kScreenWidth - kDialogWidth);
            window_y =
                std::clamp(window_y, 0.0f, kScreenHeight - kDialogHeight);
            win_sys.set_window_position(window_x, window_y);
          } else if (win_sys.dialog_contains(event.xmotion.x,
                                             event.xmotion.y)) {
            /* Do not highlight icons obscured by the dialog window */
            win_sys.set_highlight(-1);
          } else {
            win_sys.set_highlight(
                win_sys.icon_at(event.xmotion.x, event.xmotion.y));
          }
          need_redraw = true;
          break;
        }
        case KeyPress: {
          if (XLookupKeysym(&event.xkey, 0) == XK_Escape) {
            running = false;
          }
          break;
        }
        case ClientMessage: {
          if ((Atom)event.xclient.data.l[0] == ctx.wm_delete_atom()) {
            running = false;
          }
          break;
        }
        default:
          break;
      }
    }

    /* Tick the clock once per second */
    std::time_t now = std::time(nullptr);
    if (now != last_second) {
      last_second = now;
      win_sys.refresh();
      need_redraw = true;
    }

    if (running && need_redraw) {
      ctx.clear(0.0f, 0.0f, 0.0f);
      win_sys.draw(color_shader, tex_shader);
      ctx.swap_buffers();
      need_redraw = false;
    }
  }

  return 0;
}
