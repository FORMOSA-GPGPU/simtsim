#include "texture.h"

#include <glad/gles2.h>

#include <cstdio>
#include <string>

#include "util.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

void Texture::init(const std::string &filename) {
  int n;
  stbi_set_flip_vertically_on_load(true);
  uint8_t *buf_ = stbi_load(filename.c_str(), &width, &height, &n, 0);
  if (!buf_) {
    error("Error loading texture file");
  }

  glGenTextures(1, &tex_id);
  glBindTexture(GL_TEXTURE_2D, tex_id);

  GLenum format;
  switch (n) {
    case 1:
      format = GL_RED;
      break;
    case 2:
      format = GL_RG;
      break;
    case 3:
      format = GL_RGB;
      break;
    case 4:
      format = GL_RGBA;
      break;
    default:
      error("Texture color channel error");
      format = GL_RGBA;
  }

  glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format,
               GL_UNSIGNED_BYTE, buf_);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glBindTexture(GL_TEXTURE_2D, 0);

  stbi_image_free(buf_);
}

Texture::Texture(const std::string &filename) { init(filename); }

Texture::~Texture() { glDeleteTextures(1, &tex_id); }

void Texture::use(GLenum tex) {
  glActiveTexture(tex);
  glBindTexture(GL_TEXTURE_2D, tex_id);
}
