/* CUDA port of host_sw/opencl/rodinia/lud for the GPUOcelot baseline. Same
   three kernels with BLOCK_SIZE 16, same sweep over the diagonal blocks, same
   internally generated matrix, same LU verification. */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>

#include "common/bench.h"

#define BLOCK_SIZE 16
#define MIN(i, j) ((i) < (j) ? (i) : (j))

__global__ void lud_diagonal(float *m, int matrix_dim, int offset) {
  __shared__ float shadow[BLOCK_SIZE * BLOCK_SIZE];

  int i, j;
  int tx = threadIdx.x;

  int array_offset = offset * matrix_dim + offset;
  for (i = 0; i < BLOCK_SIZE; i++) {
    shadow[i * BLOCK_SIZE + tx] = m[array_offset + tx];
    array_offset += matrix_dim;
  }

  __syncthreads();

  for (i = 0; i < BLOCK_SIZE - 1; i++) {
    if (tx > i) {
      for (j = 0; j < i; j++) {
        shadow[tx * BLOCK_SIZE + i] -=
            shadow[tx * BLOCK_SIZE + j] * shadow[j * BLOCK_SIZE + i];
      }
      shadow[tx * BLOCK_SIZE + i] /= shadow[i * BLOCK_SIZE + i];
    }

    __syncthreads();
    if (tx > i) {
      for (j = 0; j < i + 1; j++) {
        shadow[(i + 1) * BLOCK_SIZE + tx] -=
            shadow[(i + 1) * BLOCK_SIZE + j] * shadow[j * BLOCK_SIZE + tx];
      }
    }

    __syncthreads();
  }

  array_offset = (offset + 1) * matrix_dim + offset;
  for (i = 1; i < BLOCK_SIZE; i++) {
    m[array_offset + tx] = shadow[i * BLOCK_SIZE + tx];
    array_offset += matrix_dim;
  }
}

__global__ void lud_perimeter(float *m, int matrix_dim, int offset) {
  __shared__ float dia[BLOCK_SIZE * BLOCK_SIZE];
  __shared__ float peri_row[BLOCK_SIZE * BLOCK_SIZE];
  __shared__ float peri_col[BLOCK_SIZE * BLOCK_SIZE];

  int i, j, array_offset;
  int idx;

  int bx = blockIdx.x;
  int tx = threadIdx.x;

  if (tx < BLOCK_SIZE) {
    idx = tx;
    array_offset = offset * matrix_dim + offset;
    for (i = 0; i < BLOCK_SIZE / 2; i++) {
      dia[i * BLOCK_SIZE + idx] = m[array_offset + idx];
      array_offset += matrix_dim;
    }

    array_offset = offset * matrix_dim + offset;
    for (i = 0; i < BLOCK_SIZE; i++) {
      peri_row[i * BLOCK_SIZE + idx] =
          m[array_offset + (bx + 1) * BLOCK_SIZE + idx];
      array_offset += matrix_dim;
    }

  } else {
    idx = tx - BLOCK_SIZE;

    array_offset = (offset + BLOCK_SIZE / 2) * matrix_dim + offset;
    for (i = BLOCK_SIZE / 2; i < BLOCK_SIZE; i++) {
      dia[i * BLOCK_SIZE + idx] = m[array_offset + idx];
      array_offset += matrix_dim;
    }

    array_offset = (offset + (bx + 1) * BLOCK_SIZE) * matrix_dim + offset;
    for (i = 0; i < BLOCK_SIZE; i++) {
      peri_col[i * BLOCK_SIZE + idx] = m[array_offset + idx];
      array_offset += matrix_dim;
    }
  }
  __syncthreads();

  if (tx < BLOCK_SIZE) { /* peri-row */
    idx = tx;
    for (i = 1; i < BLOCK_SIZE; i++) {
      for (j = 0; j < i; j++) {
        peri_row[i * BLOCK_SIZE + idx] -=
            dia[i * BLOCK_SIZE + j] * peri_row[j * BLOCK_SIZE + idx];
      }
    }
  } else { /* peri-col */
    idx = tx - BLOCK_SIZE;
    for (i = 0; i < BLOCK_SIZE; i++) {
      for (j = 0; j < i; j++) {
        peri_col[idx * BLOCK_SIZE + i] -=
            peri_col[idx * BLOCK_SIZE + j] * dia[j * BLOCK_SIZE + i];
      }
      peri_col[idx * BLOCK_SIZE + i] /= dia[i * BLOCK_SIZE + i];
    }
  }

  __syncthreads();

  if (tx < BLOCK_SIZE) { /* peri-row */
    idx = tx;
    array_offset = (offset + 1) * matrix_dim + offset;
    for (i = 1; i < BLOCK_SIZE; i++) {
      m[array_offset + (bx + 1) * BLOCK_SIZE + idx] =
          peri_row[i * BLOCK_SIZE + idx];
      array_offset += matrix_dim;
    }
  } else { /* peri-col */
    idx = tx - BLOCK_SIZE;
    array_offset = (offset + (bx + 1) * BLOCK_SIZE) * matrix_dim + offset;
    for (i = 0; i < BLOCK_SIZE; i++) {
      m[array_offset + idx] = peri_col[i * BLOCK_SIZE + idx];
      array_offset += matrix_dim;
    }
  }
}

__global__ void lud_internal(float *m, int matrix_dim, int offset) {
  __shared__ float peri_row[BLOCK_SIZE * BLOCK_SIZE];
  __shared__ float peri_col[BLOCK_SIZE * BLOCK_SIZE];

  int bx = blockIdx.x;
  int by = blockIdx.y;

  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int i;
  float sum;

  int global_row_id = offset + (by + 1) * BLOCK_SIZE;
  int global_col_id = offset + (bx + 1) * BLOCK_SIZE;

  peri_row[ty * BLOCK_SIZE + tx] =
      m[(offset + ty) * matrix_dim + global_col_id + tx];
  peri_col[ty * BLOCK_SIZE + tx] =
      m[(global_row_id + ty) * matrix_dim + offset + tx];

  __syncthreads();

  sum = 0;
  for (i = 0; i < BLOCK_SIZE; i++) {
    sum += peri_col[ty * BLOCK_SIZE + i] * peri_row[i * BLOCK_SIZE + tx];
  }
  m[(global_row_id + ty) * matrix_dim + global_col_id + tx] -= sum;
}

/* Same generator as common.c create_matrix(). */
static float *create_matrix(int size) {
  float lamda = -0.001;
  float *coe = (float *)malloc(sizeof(float) * (2 * size - 1));

  for (int i = 0; i < size; i++) {
    float coe_i = 10 * exp(lamda * i);
    coe[size - 1 + i] = coe_i;
    coe[size - 1 - i] = coe_i;
  }

  float *m = (float *)malloc(sizeof(float) * size * size);
  for (int i = 0; i < size; i++) {
    for (int j = 0; j < size; j++) {
      m[i * size + j] = coe[size - 1 - i + j];
    }
  }

  free(coe);
  return m;
}

/* Same check as common.c lud_verify(), but reported as a pass or fail. */
static int lud_verify(float *m, float *lu, int matrix_dim) {
  float *tmp = (float *)malloc(matrix_dim * matrix_dim * sizeof(float));
  int mismatches = 0;

  for (int i = 0; i < matrix_dim; i++) {
    for (int j = 0; j < matrix_dim; j++) {
      float sum = 0;
      for (int k = 0; k <= MIN(i, j); k++) {
        float l = (i == k) ? 1 : lu[i * matrix_dim + k];
        float u = lu[k * matrix_dim + j];
        sum += l * u;
      }
      tmp[i * matrix_dim + j] = sum;
    }
  }

  for (int i = 0; i < matrix_dim; i++) {
    for (int j = 0; j < matrix_dim; j++) {
      if (fabs(m[i * matrix_dim + j] - tmp[i * matrix_dim + j]) > 0.0001) {
        if (mismatches < 8) {
          printf("dismatch at (%d, %d): (o)%f (n)%f\n", i, j,
                 m[i * matrix_dim + j], tmp[i * matrix_dim + j]);
        }
        mismatches++;
      }
    }
  }

  free(tmp);
  return mismatches;
}

static struct option long_options[] = {{"input", 1, NULL, 'i'},
                                       {"size", 1, NULL, 's'},
                                       {"verify", 0, NULL, 'v'},
                                       {0, 0, 0, 0}};

int main(int argc, char *argv[]) {
  ocelot_bench::init();

  printf("WG size of kernel = %d X %d\n", BLOCK_SIZE, BLOCK_SIZE);

  int matrix_dim = 32;
  int do_verify = 0;
  int opt, option_index = 0;

  while ((opt = getopt_long(argc, argv, "::vs:i:", long_options,
                            &option_index)) != -1) {
    switch (opt) {
      case 'v':
        do_verify = 1;
        break;
      case 's':
        matrix_dim = atoi(optarg);
        printf("Generate input matrix internally, size =%d\n", matrix_dim);
        break;
      default:
        fprintf(stderr, "Usage: %s [-v] [-s matrix_size]\n", argv[0]);
        exit(EXIT_FAILURE);
    }
  }

  float *m = create_matrix(matrix_dim);
  float *mm = NULL;
  if (do_verify) {
    mm = (float *)malloc(matrix_dim * matrix_dim * sizeof(float));
    memcpy(mm, m, matrix_dim * matrix_dim * sizeof(float));
  }

  float *d_m;
  cudaMalloc((void **)&d_m, matrix_dim * matrix_dim * sizeof(float));
  cudaMemcpy(d_m, m, matrix_dim * matrix_dim * sizeof(float),
             cudaMemcpyHostToDevice);

  int i = 0;
  for (i = 0; i < matrix_dim - BLOCK_SIZE; i += BLOCK_SIZE) {
    int blocks = (matrix_dim - i) / BLOCK_SIZE - 1;

    ocelot_bench::begin();
    lud_diagonal<<<1, BLOCK_SIZE>>>(d_m, matrix_dim, i);
    lud_perimeter<<<blocks, BLOCK_SIZE * 2>>>(d_m, matrix_dim, i);
    lud_internal<<<dim3(blocks, blocks), dim3(BLOCK_SIZE, BLOCK_SIZE)>>>(
        d_m, matrix_dim, i);
    ocelot_bench::end();
  }

  ocelot_bench::begin();
  lud_diagonal<<<1, BLOCK_SIZE>>>(d_m, matrix_dim, i);
  ocelot_bench::end();

  cudaMemcpy(m, d_m, matrix_dim * matrix_dim * sizeof(float),
             cudaMemcpyDeviceToHost);
  cudaFree(d_m);

  int mismatches = 0;
  if (do_verify) {
    printf(">>>Verify<<<<\n");
    mismatches = lud_verify(mm, m, matrix_dim);
    free(mm);
  }

  free(m);

  if (mismatches != 0) {
    printf("Failed! %d mismatches\n", mismatches);
    return 1;
  }

  ocelot_bench::report();
  printf("Passed!\n");
  return 0;
}
