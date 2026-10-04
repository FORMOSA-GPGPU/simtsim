#include "util.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

void error(const std::string &message) { throw std::runtime_error(message); }

void warning(const std::string &message) {
  fprintf(stderr, "\x1b[33mWarning: %s\x1b[0m\n", message.c_str());
}

void gl_probe_error() {
  GLenum err = glGetError();
  if (err != GL_NO_ERROR) {
    fprintf(stderr, "Error: GL 0x%x\n", err);
    throw std::runtime_error("GL error");
  }
}
