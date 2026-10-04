#pragma once
#include <glad/gles2.h>

#include <string>

class Texture {
 public:
  Texture() = delete;
  Texture(const std::string &filename);
  ~Texture();

  void use(GLenum tex);

 private:
  GLuint tex_id = 0;
  int width;
  int height;

  void init(const std::string &filename);
};
