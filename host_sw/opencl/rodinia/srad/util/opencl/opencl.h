#pragma once

#include <CL/cl.h>

char *load_kernel_source(const char *filename);
void fatal(const char *s);
void fatal_CL(cl_int error, int line_no);
