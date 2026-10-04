#pragma once
#include <glad/gles2.h>

#include <glm/glm.hpp>
#include <string>

class Shader {
 public:
  Shader() = delete;
  Shader(const std::string &vs_file, const std::string &fs_file);
  static Shader from_string(const std::string &vs_src,
                            const std::string &fs_src);
  ~Shader();
  void use();
  bool set_int(const std::string &name, int val);
  bool set_float(const std::string &name, float val);
  bool set_vec2(const std::string &name, const glm::vec2 &val);
  bool set_vec3(const std::string &name, const glm::vec3 &val);
  bool set_vec4(const std::string &name, const glm::vec4 &val);
  bool set_mat2(const std::string &name, const glm::mat2 &val);
  bool set_mat3(const std::string &name, const glm::mat3 &val);
  bool set_mat4(const std::string &name, const glm::mat4 &val);

 private:
  GLint program_id_;

  Shader(const std::string &vs_src, const std::string &fs_src,
         bool /*from_src*/);
  void compile_shader_src(GLint shader, const std::string &src,
                          const std::string &label);
  void link_program();
  std::string read_file(const std::string &file);
};
