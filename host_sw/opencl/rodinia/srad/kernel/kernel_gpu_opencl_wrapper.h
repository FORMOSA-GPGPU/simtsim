#pragma once

#include "./../main.h"

void kernel_gpu_opencl_wrapper(fp *image, int nr, int nc, long ne, int niter,
                               fp lambda, long ne_roi, int *i_n, int *i_s,
                               int *j_e, int *j_w, int mem_size_i,
                               int mem_size_j);
