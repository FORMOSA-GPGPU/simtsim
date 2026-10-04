#pragma once
#include <glad/gles2.h>

#include <string>

void error(const std::string &message);
void warning(const std::string &message);
void gl_probe_error();
