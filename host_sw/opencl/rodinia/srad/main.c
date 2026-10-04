#include "./main.h"

#include <stdio.h>
#include <stdlib.h>

#include "./kernel/kernel_gpu_opencl_wrapper.h"
#include "./util/graphics/graphics.h"
#include "./util/graphics/resize.h"
#include "./util/timer/timer.h"

#ifndef INPUT_IMAGE_PATH
#define INPUT_IMAGE_PATH "./data/image.pgm"
#endif

#ifndef OUTPUT_IMAGE_PATH
#define OUTPUT_IMAGE_PATH "./image_out.pgm"
#endif

int main(int argc, char *argv[]) {
  long long time0;
  long long time1;
  long long time2;
  long long time3;
  long long time4;
  long long time5;
  long long time6;
  fp *image_ori;
  fp *image;
  int image_ori_rows;
  int image_ori_cols;
  long image_ori_elem;
  int nr;
  int nc;
  long ne;
  int niter;
  fp lambda;
  int r1;
  int r2;
  int c1;
  int c2;
  long ne_roi;
  int *i_n;
  int *i_s;
  int *j_e;
  int *j_w;
  long i;
  long j;
  int mem_size_i;
  int mem_size_j;

  printf("WG size of kernel = %d\n", NUMBER_THREADS);
  time0 = get_time();

  if (argc != 5) {
    printf("Usage: %s <iterations> <lambda> <rows> <cols>\n", argv[0]);
    return 1;
  }

  niter = atoi(argv[1]);
  lambda = (fp)atof(argv[2]);
  nr = atoi(argv[3]);
  nc = atoi(argv[4]);
  time1 = get_time();

  image_ori_rows = 502;
  image_ori_cols = 458;
  image_ori_elem = image_ori_rows * image_ori_cols;
  image_ori = (fp *)malloc(sizeof(fp) * image_ori_elem);
  if (image_ori == NULL) {
    printf("ERROR: failed to allocate input image\n");
    return 1;
  }

  read_graphics(INPUT_IMAGE_PATH, image_ori, image_ori_rows, image_ori_cols, 1);

  ne = nr * nc;
  image = (fp *)malloc(sizeof(fp) * ne);
  if (image == NULL) {
    printf("ERROR: failed to allocate resized image\n");
    free(image_ori);
    return 1;
  }

  resize(image_ori, image_ori_rows, image_ori_cols, image, nr, nc, 1);
  time2 = get_time();

  r1 = 0;
  r2 = nr - 1;
  c1 = 0;
  c2 = nc - 1;
  ne_roi = (r2 - r1 + 1) * (c2 - c1 + 1);

  mem_size_i = sizeof(int) * nr;
  mem_size_j = sizeof(int) * nc;
  i_n = (int *)malloc(mem_size_i);
  i_s = (int *)malloc(mem_size_i);
  j_w = (int *)malloc(mem_size_j);
  j_e = (int *)malloc(mem_size_j);
  if (i_n == NULL || i_s == NULL || j_w == NULL || j_e == NULL) {
    printf("ERROR: failed to allocate neighbor indices\n");
    free(image_ori);
    free(image);
    free(i_n);
    free(i_s);
    free(j_w);
    free(j_e);
    return 1;
  }

  for (i = 0; i < nr; i++) {
    i_n[i] = (int)i - 1;
    i_s[i] = (int)i + 1;
  }
  for (j = 0; j < nc; j++) {
    j_w[j] = (int)j - 1;
    j_e[j] = (int)j + 1;
  }

  i_n[0] = 0;
  i_s[nr - 1] = nr - 1;
  j_w[0] = 0;
  j_e[nc - 1] = nc - 1;
  time3 = get_time();

  kernel_gpu_opencl_wrapper(image, nr, nc, ne, niter, lambda, ne_roi, i_n, i_s,
                            j_e, j_w, mem_size_i, mem_size_j);
  time4 = get_time();

  write_graphics(OUTPUT_IMAGE_PATH, image, nr, nc, 1, 255);
  time5 = get_time();

  free(image_ori);
  free(image);
  free(i_n);
  free(i_s);
  free(j_w);
  free(j_e);
  time6 = get_time();

  printf("Time spent in different stages of the application:\n");
  printf("%.12f s, %.12f %% : READ COMMAND LINE PARAMETERS\n",
         (fp)(time1 - time0) / 1000000,
         (fp)(time1 - time0) / (fp)(time5 - time0) * 100);
  printf("%.12f s, %.12f %% : READ AND RESIZE INPUT IMAGE FROM FILE\n",
         (fp)(time2 - time1) / 1000000,
         (fp)(time2 - time1) / (fp)(time5 - time0) * 100);
  printf("%.12f s, %.12f %% : SETUP\n", (fp)(time3 - time2) / 1000000,
         (fp)(time3 - time2) / (fp)(time5 - time0) * 100);
  printf("%.12f s, %.12f %% : KERNEL\n", (fp)(time4 - time3) / 1000000,
         (fp)(time4 - time3) / (fp)(time5 - time0) * 100);
  printf("%.12f s, %.12f %% : FREE MEMORY\n", (fp)(time6 - time5) / 1000000,
         (fp)(time6 - time5) / (fp)(time5 - time0) * 100);
  printf("Total time:\n");
  printf("%.12f s\n", (fp)(time5 - time0) / 1000000);

  return 0;
}
