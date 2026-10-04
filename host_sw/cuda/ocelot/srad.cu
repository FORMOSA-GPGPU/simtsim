/* CUDA port of host_sw/opencl/rodinia/srad for the GPUOcelot baseline. Same six
   kernels, same 256-thread work group, same image read and resize, same
   iteration schedule. The OpenCL host writes an output image but never checks
   it, so a CPU reference running the identical sequence is added here. */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/bench.h"

#define fp float
#define NUMBER_THREADS 256

#ifndef INPUT_IMAGE_PATH
#define INPUT_IMAGE_PATH "host_sw/opencl/rodinia/srad/data/image.pgm"
#endif

#ifndef OUTPUT_IMAGE_PATH
#define OUTPUT_IMAGE_PATH "image_out.pgm"
#endif

__global__ void extract_kernel(long d_ne, fp *d_i) {
  int ei = blockIdx.x * NUMBER_THREADS + threadIdx.x;

  if (ei < d_ne) {
    d_i[ei] = exp(d_i[ei] / 255);
  }
}

__global__ void prepare_kernel(long d_ne, fp *d_i, fp *d_sums, fp *d_sums2) {
  int ei = blockIdx.x * NUMBER_THREADS + threadIdx.x;

  if (ei < d_ne) {
    d_sums[ei] = d_i[ei];
    d_sums2[ei] = d_i[ei] * d_i[ei];
  }
}

__global__ void reduce_kernel(long d_ne, long d_no, int d_mul, fp *d_sums,
                              fp *d_sums2, int grid_dim) {
  int bx = blockIdx.x;
  int tx = threadIdx.x;
  int base = bx * NUMBER_THREADS;
  int out_index = base * d_mul;
  int count = NUMBER_THREADS;
  fp sum = 0;
  fp sum2 = 0;

  if (tx != 0 || base >= d_no) {
    return;
  }

  if (bx == grid_dim - 1 && d_no - base < NUMBER_THREADS) {
    count = (int)(d_no - base);
  }

  for (int i = 0; i < count; i++) {
    int src_index = (base + i) * d_mul;
    if (src_index < d_ne) {
      sum += d_sums[src_index];
      sum2 += d_sums2[src_index];
    }
  }

  d_sums[out_index] = sum;
  d_sums2[out_index] = sum2;
}

__global__ void srad_kernel(fp d_lambda, int d_nr, int d_nc, long d_ne,
                            int *d_i_n, int *d_i_s, int *d_j_e, int *d_j_w,
                            fp *d_d_n, fp *d_d_s, fp *d_d_e, fp *d_d_w,
                            fp d_q0sqr, fp *d_c, fp *d_i) {
  int ei = blockIdx.x * NUMBER_THREADS + threadIdx.x;
  int row = (ei + 1) % d_nr - 1;
  int col = (ei + 1) / d_nr;
  fp d_jc;
  fp d_d_n_loc;
  fp d_d_s_loc;
  fp d_d_w_loc;
  fp d_d_e_loc;
  fp d_c_loc;
  fp d_g2;
  fp d_l;
  fp d_num;
  fp d_den;
  fp d_qsqr;

  if ((ei + 1) % d_nr == 0) {
    row = d_nr - 1;
    col = col - 1;
  }

  if (ei < d_ne) {
    d_jc = d_i[ei];
    d_d_n_loc = d_i[d_i_n[row] + d_nr * col] - d_jc;
    d_d_s_loc = d_i[d_i_s[row] + d_nr * col] - d_jc;
    d_d_w_loc = d_i[row + d_nr * d_j_w[col]] - d_jc;
    d_d_e_loc = d_i[row + d_nr * d_j_e[col]] - d_jc;

    d_g2 = (d_d_n_loc * d_d_n_loc + d_d_s_loc * d_d_s_loc +
            d_d_w_loc * d_d_w_loc + d_d_e_loc * d_d_e_loc) /
           (d_jc * d_jc);
    d_l = (d_d_n_loc + d_d_s_loc + d_d_w_loc + d_d_e_loc) / d_jc;
    d_num = (0.5f * d_g2) - ((1.0f / 16.0f) * (d_l * d_l));
    d_den = 1 + (0.25f * d_l);
    d_qsqr = d_num / (d_den * d_den);
    d_den = (d_qsqr - d_q0sqr) / (d_q0sqr * (1 + d_q0sqr));
    d_c_loc = 1.0f / (1.0f + d_den);

    if (d_c_loc < 0) {
      d_c_loc = 0;
    } else if (d_c_loc > 1) {
      d_c_loc = 1;
    }

    d_d_n[ei] = d_d_n_loc;
    d_d_s[ei] = d_d_s_loc;
    d_d_w[ei] = d_d_w_loc;
    d_d_e[ei] = d_d_e_loc;
    d_c[ei] = d_c_loc;
  }
}

__global__ void srad2_kernel(fp d_lambda, int d_nr, int d_nc, long d_ne,
                             int *d_i_n, int *d_i_s, int *d_j_e, int *d_j_w,
                             fp *d_d_n, fp *d_d_s, fp *d_d_e, fp *d_d_w,
                             fp *d_c, fp *d_i) {
  int ei = blockIdx.x * NUMBER_THREADS + threadIdx.x;
  int row = (ei + 1) % d_nr - 1;
  int col = (ei + 1) / d_nr;
  fp d_c_n;
  fp d_c_s;
  fp d_c_w;
  fp d_c_e;
  fp d_d;

  if ((ei + 1) % d_nr == 0) {
    row = d_nr - 1;
    col = col - 1;
  }

  if (ei < d_ne) {
    d_c_n = d_c[ei];
    d_c_s = d_c[d_i_s[row] + d_nr * col];
    d_c_w = d_c[ei];
    d_c_e = d_c[row + d_nr * d_j_e[col]];
    d_d = d_c_n * d_d_n[ei] + d_c_s * d_d_s[ei] + d_c_w * d_d_w[ei] +
          d_c_e * d_d_e[ei];
    d_i[ei] = d_i[ei] + 0.25f * d_lambda * d_d;
  }
}

__global__ void compress_kernel(long d_ne, fp *d_i) {
  int ei = blockIdx.x * NUMBER_THREADS + threadIdx.x;

  if (ei < d_ne) {
    d_i[ei] = log(d_i[ei]) * 255;
  }
}

/* Same reader, resizer and writer as util/graphics. */
static void read_graphics(const char *filename, fp *input, int data_rows,
                          int data_cols, int major) {
  FILE *fid = fopen(filename, "r");
  if (fid == NULL) {
    printf("The file was not opened for reading\n");
    exit(1);
  }

  int i = 0;
  while (i < 3) {
    char c = (char)fgetc(fid);
    if (c == '\n') {
      i = i + 1;
    }
  }

  for (i = 0; i < data_rows; i++) {
    for (int j = 0; j < data_cols; j++) {
      int temp;
      if (fscanf(fid, "%d", &temp) != 1) {
        printf("The file did not contain enough image data\n");
        fclose(fid);
        exit(1);
      }
      if (major == 0) {
        input[i * data_cols + j] = (fp)temp;
      } else {
        input[j * data_rows + i] = (fp)temp;
      }
    }
  }

  fclose(fid);
}

static void write_graphics(const char *filename, fp *input, int data_rows,
                           int data_cols, int major, int data_range) {
  FILE *fid = fopen(filename, "w");
  if (fid == NULL) {
    printf("The file was not created/opened for writing\n");
    return;
  }

  fprintf(fid, "P2\n");
  fprintf(fid, "%d %d\n", data_cols, data_rows);
  fprintf(fid, "%d\n", data_range);

  for (int i = 0; i < data_rows; i++) {
    for (int j = 0; j < data_cols; j++) {
      if (major == 0) {
        fprintf(fid, "%d ", (int)input[i * data_cols + j]);
      } else {
        fprintf(fid, "%d ", (int)input[j * data_rows + i]);
      }
    }
    fprintf(fid, "\n");
  }

  fclose(fid);
}

static void resize(fp *input, int input_rows, int input_cols, fp *output,
                   int output_rows, int output_cols, int major) {
  int i, j, i2, j2;

  if (major == 0) {
    for (i = 0, i2 = 0; i < output_rows; i++, i2++) {
      if (i2 >= input_rows) {
        i2 = i2 - input_rows;
      }
      for (j = 0, j2 = 0; j < output_cols; j++, j2++) {
        if (j2 >= input_cols) {
          j2 = j2 - input_cols;
        }
        output[i * output_cols + j] = input[i2 * input_cols + j2];
      }
    }
  } else {
    for (j = 0, j2 = 0; j < output_cols; j++, j2++) {
      if (j2 >= input_cols) {
        j2 = j2 - input_cols;
      }
      for (i = 0, i2 = 0; i < output_rows; i++, i2++) {
        if (i2 >= input_rows) {
          i2 = i2 - input_rows;
        }
        output[j * output_rows + i] = input[j2 * input_rows + i2];
      }
    }
  }
}

/* Reference filter. Every stage evaluates the same expressions in the same
   order as the kernels above, including the block-serial reduction, so the two
   results only differ by the host and device transcendental functions. */
static void srad_cpu(fp *image, int nr, int nc, long ne, int niter, fp lambda,
                     long ne_roi, int *i_n, int *i_s, int *j_e, int *j_w) {
  fp *sums = (fp *)malloc(sizeof(fp) * ne);
  fp *sums2 = (fp *)malloc(sizeof(fp) * ne);
  fp *d_n = (fp *)malloc(sizeof(fp) * ne);
  fp *d_s = (fp *)malloc(sizeof(fp) * ne);
  fp *d_w = (fp *)malloc(sizeof(fp) * ne);
  fp *d_e = (fp *)malloc(sizeof(fp) * ne);
  fp *c = (fp *)malloc(sizeof(fp) * ne);

  for (long ei = 0; ei < ne; ei++) {
    image[ei] = exp(image[ei] / 255);
  }

  int blocks_work_size = (int)(ne / NUMBER_THREADS);
  if (ne % NUMBER_THREADS != 0) {
    blocks_work_size++;
  }

  for (int iter = 0; iter < niter; iter++) {
    for (long ei = 0; ei < ne; ei++) {
      sums[ei] = image[ei];
      sums2[ei] = image[ei] * image[ei];
    }

    int blocks2_work_size = blocks_work_size;
    long no = ne;
    int mul = 1;
    while (blocks2_work_size != 0) {
      for (int bx = 0; bx < blocks2_work_size; bx++) {
        int base = bx * NUMBER_THREADS;
        if (base >= no) {
          continue;
        }
        int out_index = base * mul;
        int count = NUMBER_THREADS;
        if (bx == blocks2_work_size - 1 && no - base < NUMBER_THREADS) {
          count = (int)(no - base);
        }
        fp sum = 0;
        fp sum2 = 0;
        for (int i = 0; i < count; i++) {
          int src_index = (base + i) * mul;
          if (src_index < ne) {
            sum += sums[src_index];
            sum2 += sums2[src_index];
          }
        }
        sums[out_index] = sum;
        sums2[out_index] = sum2;
      }

      no = blocks2_work_size;
      if (blocks2_work_size == 1) {
        blocks2_work_size = 0;
      } else {
        mul = mul * NUMBER_THREADS;
        int blocks_x = blocks2_work_size / NUMBER_THREADS;
        if (blocks2_work_size % NUMBER_THREADS != 0) {
          blocks_x = blocks_x + 1;
        }
        blocks2_work_size = blocks_x;
      }
    }

    fp total = sums[0];
    fp total2 = sums2[0];
    fp mean_roi = total / (fp)ne_roi;
    fp mean_roi2 = mean_roi * mean_roi;
    fp var_roi = (total2 / (fp)ne_roi) - mean_roi2;
    fp q0sqr = var_roi / mean_roi2;

    for (long ei = 0; ei < ne; ei++) {
      int row = (ei + 1) % nr - 1;
      int col = (ei + 1) / nr;
      if ((ei + 1) % nr == 0) {
        row = nr - 1;
        col = col - 1;
      }

      fp jc = image[ei];
      fp dn = image[i_n[row] + nr * col] - jc;
      fp ds = image[i_s[row] + nr * col] - jc;
      fp dw = image[row + nr * j_w[col]] - jc;
      fp de = image[row + nr * j_e[col]] - jc;

      fp g2 = (dn * dn + ds * ds + dw * dw + de * de) / (jc * jc);
      fp l = (dn + ds + dw + de) / jc;
      fp num = (0.5f * g2) - ((1.0f / 16.0f) * (l * l));
      fp den = 1 + (0.25f * l);
      fp qsqr = num / (den * den);
      den = (qsqr - q0sqr) / (q0sqr * (1 + q0sqr));
      fp c_loc = 1.0f / (1.0f + den);

      if (c_loc < 0) {
        c_loc = 0;
      } else if (c_loc > 1) {
        c_loc = 1;
      }

      d_n[ei] = dn;
      d_s[ei] = ds;
      d_w[ei] = dw;
      d_e[ei] = de;
      c[ei] = c_loc;
    }

    for (long ei = 0; ei < ne; ei++) {
      int row = (ei + 1) % nr - 1;
      int col = (ei + 1) / nr;
      if ((ei + 1) % nr == 0) {
        row = nr - 1;
        col = col - 1;
      }

      fp c_n = c[ei];
      fp c_s = c[i_s[row] + nr * col];
      fp c_w = c[ei];
      fp c_e = c[row + nr * j_e[col]];
      fp d = c_n * d_n[ei] + c_s * d_s[ei] + c_w * d_w[ei] + c_e * d_e[ei];
      image[ei] = image[ei] + 0.25f * lambda * d;
    }
  }

  for (long ei = 0; ei < ne; ei++) {
    image[ei] = log(image[ei]) * 255;
  }

  free(sums);
  free(sums2);
  free(d_n);
  free(d_s);
  free(d_w);
  free(d_e);
  free(c);
}

int main(int argc, char *argv[]) {
  ocelot_bench::init();

  printf("WG size of kernel = %d\n", NUMBER_THREADS);

  if (argc != 5) {
    printf("Usage: %s <iterations> <lambda> <rows> <cols>\n", argv[0]);
    return 1;
  }

  int niter = atoi(argv[1]);
  fp lambda = (fp)atof(argv[2]);
  int nr = atoi(argv[3]);
  int nc = atoi(argv[4]);

  int image_ori_rows = 502;
  int image_ori_cols = 458;
  long image_ori_elem = image_ori_rows * image_ori_cols;
  fp *image_ori = (fp *)malloc(sizeof(fp) * image_ori_elem);

  read_graphics(INPUT_IMAGE_PATH, image_ori, image_ori_rows, image_ori_cols, 1);

  long ne = (long)nr * nc;
  fp *image = (fp *)malloc(sizeof(fp) * ne);
  resize(image_ori, image_ori_rows, image_ori_cols, image, nr, nc, 1);

  fp *reference = (fp *)malloc(sizeof(fp) * ne);
  memcpy(reference, image, sizeof(fp) * ne);

  long ne_roi = (long)nr * nc;

  int mem_size_i = sizeof(int) * nr;
  int mem_size_j = sizeof(int) * nc;
  int *i_n = (int *)malloc(mem_size_i);
  int *i_s = (int *)malloc(mem_size_i);
  int *j_w = (int *)malloc(mem_size_j);
  int *j_e = (int *)malloc(mem_size_j);

  for (int i = 0; i < nr; i++) {
    i_n[i] = i - 1;
    i_s[i] = i + 1;
  }
  for (int j = 0; j < nc; j++) {
    j_w[j] = j - 1;
    j_e[j] = j + 1;
  }

  i_n[0] = 0;
  i_s[nr - 1] = nr - 1;
  j_w[0] = 0;
  j_e[nc - 1] = nc - 1;

  int mem_size = sizeof(fp) * ne;
  fp *d_i, *d_d_n, *d_d_s, *d_d_w, *d_d_e, *d_c, *d_sums, *d_sums2;
  int *d_i_n, *d_i_s, *d_j_e, *d_j_w;

  cudaMalloc((void **)&d_i, mem_size);
  cudaMalloc((void **)&d_i_n, mem_size_i);
  cudaMalloc((void **)&d_i_s, mem_size_i);
  cudaMalloc((void **)&d_j_e, mem_size_j);
  cudaMalloc((void **)&d_j_w, mem_size_j);
  cudaMalloc((void **)&d_d_n, mem_size);
  cudaMalloc((void **)&d_d_s, mem_size);
  cudaMalloc((void **)&d_d_w, mem_size);
  cudaMalloc((void **)&d_d_e, mem_size);
  cudaMalloc((void **)&d_c, mem_size);
  cudaMalloc((void **)&d_sums, mem_size);
  cudaMalloc((void **)&d_sums2, mem_size);

  cudaMemcpy(d_i, image, mem_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_i_n, i_n, mem_size_i, cudaMemcpyHostToDevice);
  cudaMemcpy(d_i_s, i_s, mem_size_i, cudaMemcpyHostToDevice);
  cudaMemcpy(d_j_e, j_e, mem_size_j, cudaMemcpyHostToDevice);
  cudaMemcpy(d_j_w, j_w, mem_size_j, cudaMemcpyHostToDevice);

  int blocks_x = (int)(ne / NUMBER_THREADS);
  if (ne % NUMBER_THREADS != 0) {
    blocks_x = blocks_x + 1;
  }
  int blocks_work_size = blocks_x;
  printf("max # of workgroups = %d, # of threads/workgroup = %d\n",
         blocks_work_size, NUMBER_THREADS);

  ocelot_bench::begin();
  extract_kernel<<<blocks_work_size, NUMBER_THREADS>>>(ne, d_i);
  ocelot_bench::end();

  printf("Iterations Progress: ");
  for (int iter = 0; iter < niter; iter++) {
    printf("%d ", iter);
    fflush(NULL);

    ocelot_bench::begin();
    prepare_kernel<<<blocks_work_size, NUMBER_THREADS>>>(ne, d_i, d_sums,
                                                         d_sums2);
    ocelot_bench::end();

    int blocks2_work_size = blocks_work_size;
    long no = ne;
    int mul = 1;
    while (blocks2_work_size != 0) {
      ocelot_bench::begin();
      reduce_kernel<<<blocks2_work_size, NUMBER_THREADS>>>(
          ne, no, mul, d_sums, d_sums2, blocks2_work_size);
      ocelot_bench::end();

      no = blocks2_work_size;
      if (blocks2_work_size == 1) {
        blocks2_work_size = 0;
      } else {
        mul = mul * NUMBER_THREADS;
        blocks_x = blocks2_work_size / NUMBER_THREADS;
        if (blocks2_work_size % NUMBER_THREADS != 0) {
          blocks_x = blocks_x + 1;
        }
        blocks2_work_size = blocks_x;
      }
    }

    fp total, total2;
    cudaMemcpy(&total, d_sums, sizeof(fp), cudaMemcpyDeviceToHost);
    cudaMemcpy(&total2, d_sums2, sizeof(fp), cudaMemcpyDeviceToHost);

    fp mean_roi = total / (fp)ne_roi;
    fp mean_roi2 = mean_roi * mean_roi;
    fp var_roi = (total2 / (fp)ne_roi) - mean_roi2;
    fp q0sqr = var_roi / mean_roi2;

    ocelot_bench::begin();
    srad_kernel<<<blocks_work_size, NUMBER_THREADS>>>(
        lambda, nr, nc, ne, d_i_n, d_i_s, d_j_e, d_j_w, d_d_n, d_d_s, d_d_e,
        d_d_w, q0sqr, d_c, d_i);
    srad2_kernel<<<blocks_work_size, NUMBER_THREADS>>>(
        lambda, nr, nc, ne, d_i_n, d_i_s, d_j_e, d_j_w, d_d_n, d_d_s, d_d_e,
        d_d_w, d_c, d_i);
    ocelot_bench::end();
  }
  printf("\n");

  ocelot_bench::begin();
  compress_kernel<<<blocks_work_size, NUMBER_THREADS>>>(ne, d_i);
  ocelot_bench::end();

  cudaMemcpy(image, d_i, mem_size, cudaMemcpyDeviceToHost);

  srad_cpu(reference, nr, nc, ne, niter, lambda, ne_roi, i_n, i_s, j_e, j_w);

  long errors = 0;
  for (long ei = 0; ei < ne; ei++) {
    fp expected = reference[ei];
    fp got = image[ei];
    fp relative_error =
        fabs(got - expected) / fmax(fabs(expected), (fp)1.0);
    if (relative_error > 0.001f) {
      if (errors < 8) {
        printf("Mismatch at %ld: got %f, expected %f\n", ei, got, expected);
      }
      errors++;
    }
  }

  write_graphics(OUTPUT_IMAGE_PATH, image, nr, nc, 1, 255);

  cudaFree(d_i);
  cudaFree(d_c);
  cudaFree(d_i_n);
  cudaFree(d_i_s);
  cudaFree(d_j_e);
  cudaFree(d_j_w);
  cudaFree(d_d_n);
  cudaFree(d_d_s);
  cudaFree(d_d_e);
  cudaFree(d_d_w);
  cudaFree(d_sums);
  cudaFree(d_sums2);

  free(image_ori);
  free(image);
  free(reference);
  free(i_n);
  free(i_s);
  free(j_w);
  free(j_e);

  if (errors != 0) {
    printf("Failed! %ld mismatches\n", errors);
    return 1;
  }

  ocelot_bench::report();
  printf("Passed!\n");
  return 0;
}
