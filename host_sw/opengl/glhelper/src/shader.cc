#include "shader.h"

#include <cstdio>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <sstream>
#include <stdexcept>
#include <vector>

Shader Shader::from_string(const std::string &vs_src,
                           const std::string &fs_src) {
  return Shader(vs_src, fs_src, true);
}

Shader::Shader(const std::string &vs_src, const std::string &fs_src,
               bool /*from_src*/) {
  program_id_ = glCreateProgram();
  GLint vert_shader_ = glCreateShader(GL_VERTEX_SHADER);
  GLint frag_shader_ = glCreateShader(GL_FRAGMENT_SHADER);
  compile_shader_src(vert_shader_, vs_src, "<vs>");
  compile_shader_src(frag_shader_, fs_src, "<fs>");
  glAttachShader(program_id_, vert_shader_);
  glAttachShader(program_id_, frag_shader_);
  link_program();
  glDetachShader(program_id_, vert_shader_);
  glDetachShader(program_id_, frag_shader_);
  glDeleteShader(vert_shader_);
  glDeleteShader(frag_shader_);
  glUseProgram(program_id_);
}

Shader::Shader(const std::string &vs_file, const std::string &fs_file) {
  program_id_ = glCreateProgram();
  GLint vert_shader_ = glCreateShader(GL_VERTEX_SHADER);
  GLint frag_shader_ = glCreateShader(GL_FRAGMENT_SHADER);
  compile_shader_src(vert_shader_, read_file(vs_file), vs_file);
  compile_shader_src(frag_shader_, read_file(fs_file), fs_file);
  glAttachShader(program_id_, vert_shader_);
  glAttachShader(program_id_, frag_shader_);
  link_program();
  glDetachShader(program_id_, vert_shader_);
  glDetachShader(program_id_, frag_shader_);
  glDeleteShader(vert_shader_);
  glDeleteShader(frag_shader_);
  glUseProgram(program_id_);
}

std::string Shader::read_file(const std::string &file) {
  std::ifstream ifs(file);
  if (!ifs.is_open()) {
    fprintf(stderr, "Error opening %s\n", file.c_str());
    exit(-1);
  }
  std::stringstream iss;
  iss << ifs.rdbuf();
  return iss.str();
}

void Shader::compile_shader_src(GLint shader, const std::string &src,
                                const std::string &label) {
  const GLchar *arr[] = {src.c_str()};
  glShaderSource(shader, 1, arr, nullptr);
  glCompileShader(shader);

  GLint status;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
  if (status == GL_FALSE) {
    GLint infoLen = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infoLen);
    if (infoLen > 1) {
      std::vector<char> infoLog(infoLen + 1);
      glGetShaderInfoLog(shader, infoLen, NULL, infoLog.data());
      fprintf(stderr, "Error compiling shader %s:\n%s\n", label.c_str(),
              infoLog.data());
    }
    throw std::runtime_error("Shader compilation");
  }
}

void Shader::link_program() {
  glLinkProgram(program_id_);
  GLint status;
  glGetProgramiv(program_id_, GL_LINK_STATUS, &status);
  if (status == GL_FALSE) {
    GLint infoLen = 0;
    glGetProgramiv(program_id_, GL_INFO_LOG_LENGTH, &infoLen);
    if (infoLen > 1) {
      std::vector<char> infoLog(infoLen + 1);
      glGetProgramInfoLog(program_id_, infoLen, NULL, infoLog.data());
      fprintf(stderr, "Error linking program:\n%s\n", infoLog.data());
    }
    throw std::runtime_error("GL program linking");
  }
}

void Shader::use() { glUseProgram(program_id_); }

bool Shader::set_int(const std::string &name, int val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniform1i(loc, val);
  return true;
}

bool Shader::set_float(const std::string &name, float val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniform1f(loc, val);
  return true;
}

bool Shader::set_vec2(const std::string &name, const glm::vec2 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniform2fv(loc, 1, glm::value_ptr(val));
  return true;
}

bool Shader::set_vec3(const std::string &name, const glm::vec3 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniform3fv(loc, 1, glm::value_ptr(val));
  return true;
}

bool Shader::set_vec4(const std::string &name, const glm::vec4 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniform4fv(loc, 1, glm::value_ptr(val));
  return true;
}

bool Shader::set_mat2(const std::string &name, const glm::mat2 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniformMatrix2fv(loc, 1, GL_FALSE, glm::value_ptr(val));
  return true;
}

bool Shader::set_mat3(const std::string &name, const glm::mat3 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniformMatrix3fv(loc, 1, GL_FALSE, glm::value_ptr(val));
  return true;
}

bool Shader::set_mat4(const std::string &name, const glm::mat4 &val) {
  int loc = glGetUniformLocation(program_id_, name.c_str());
  glUniformMatrix4fv(loc, 1, GL_FALSE, glm::value_ptr(val));
  return true;
}

Shader::~Shader() { glDeleteProgram(program_id_); }
