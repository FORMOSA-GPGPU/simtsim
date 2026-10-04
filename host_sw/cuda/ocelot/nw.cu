/* CUDA port of host_sw/opencl/rodinia/nw for the GPUOcelot baseline. Same two
   kernels with BLOCK_SIZE 16, same diagonal-sweep schedule, same inputs. The
   OpenCL host never checks its own output, so a CPU reference of the same
   dynamic program is added here to verify the run. */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/bench.h"

#define BLOCK_SIZE 16
#define LIMIT -999

#define SCORE(i, j) input_itemsets_l[j + i * (BLOCK_SIZE + 1)]
#define REF(i, j) reference_l[j + i * BLOCK_SIZE]

static int blosum62[24][24] = {{4,  -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1,
                                -1, -2, -1, 1,  0, -3, -2, 0, -2, -1, 0,  -4},
                               {-1, 5,  0,  -2, -3, 1,  0,  -2, 0,  -3, -2, 2,
                                -1, -3, -2, -1, -1, -3, -2, -3, -1, 0,  -1, -4},
                               {-2, 0,  6,  1, -3, 0,  0,  0,  1, -3, -3, 0,
                                -2, -3, -2, 1, 0,  -4, -2, -3, 3, 0,  -1, -4},
                               {-2, -2, 1,  6, -3, 0,  2,  -1, -1, -3, -4, -1,
                                -3, -3, -1, 0, -1, -4, -3, -3, 4,  1,  -1, -4},
                               {0,  -3, -3, -3, 9,  -3, -4, -3, -3, -1, -1, -3,
                                -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4},
                               {-1, 1,  0,  0, -3, 5,  2,  -2, 0, -3, -2, 1,
                                0,  -3, -1, 0, -1, -2, -1, -2, 0, 3,  -1, -4},
                               {-1, 0,  0,  2, -4, 2,  5,  -2, 0, -3, -3, 1,
                                -2, -3, -1, 0, -1, -3, -2, -2, 1, 4,  -1, -4},
                               {0,  -2, 0,  -1, -3, -2, -2, 6,  -2, -4, -4, -2,
                                -3, -3, -2, 0,  -2, -2, -3, -3, -1, -2, -1, -4},
                               {-2, 0,  1,  -1, -3, 0,  0, -2, 8, -3, -3, -1,
                                -2, -1, -2, -1, -2, -2, 2, -3, 0, 0,  -1, -4},
                               {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4,  2,  -3,
                                1,  0,  -3, -2, -1, -3, -1, 3,  -3, -3, -1, -4},
                               {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2,  4,  -2,
                                2,  0,  -3, -2, -1, -2, -1, 1,  -4, -3, -1, -4},
                               {-1, 2,  0,  -1, -3, 1,  1,  -2, -1, -3, -2, 5,
                                -1, -3, -1, 0,  -1, -3, -2, -2, 0,  1,  -1, -4},
                               {-1, -1, -2, -3, -1, 0,  -2, -3, -2, 1,  2,  -1,
                                5,  0,  -2, -1, -1, -1, -1, 1,  -3, -1, -1, -4},
                               {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0,  0,  -3,
                                0,  6,  -4, -2, -2, 1,  3,  -1, -3, -3, -1, -4},
                               {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1,
                                -2, -4, 7,  -1, -1, -4, -3, -2, -2, -1, -2, -4},
                               {1,  -1, 1,  0, -1, 0,  0,  0,  -1, -2, -2, 0,
                                -1, -2, -1, 4, 1,  -3, -2, -2, 0,  0,  0,  -4},
                               {0,  -1, 0,  -1, -1, -1, -1, -2, -2, -1, -1, -1,
                                -1, -2, -1, 1,  5,  -2, -2, 0,  -1, -1, 0,  -4},
                               {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3,
                                -1, 1,  -4, -3, -2, 11, 2,  -3, -4, -3, -2, -4},
                               {-2, -2, -2, -3, -2, -1, -2, -3, 2,  -1, -1, -2,
                                -1, 3,  -3, -2, -2, 2,  7,  -1, -3, -2, -1, -4},
                               {0, -3, -3, -3, -1, -2, -2, -3, -3, 3,  1,  -2,
                                1, -1, -2, -2, 0,  -3, -1, 4,  -3, -2, -1, -4},
                               {-2, -1, 3,  4, -3, 0,  1,  -1, 0, -3, -4, 0,
                                -3, -3, -2, 0, -1, -4, -3, -3, 4, 1,  -1, -4},
                               {-1, 0,  0,  1, -3, 3,  4,  -2, 0, -3, -3, 1,
                                -1, -3, -1, 0, -1, -3, -2, -2, 1, 4,  -1, -4},
                               {0,  -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1,
                                -1, -1, -2, 0,  0,  -2, -1, -1, -1, -1, -1, -4},
                               {-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,
                                -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, 1}};

__device__ static int device_maximum(int a, int b, int c) {
  int k;
  if (a <= b)
    k = b;
  else
    k = a;

  if (k <= c)
    return (c);
  else
    return (k);
}

__global__ void nw_kernel1(int *reference_d, int *input_itemsets_d,
                           int *output_itemsets_d, int cols, int penalty,
                           int blk, int block_width, int worksize,
                           int offset_r, int offset_c) {
  __shared__ int input_itemsets_l[(BLOCK_SIZE + 1) * (BLOCK_SIZE + 1)];
  __shared__ int reference_l[BLOCK_SIZE * BLOCK_SIZE];

  int bx = blockIdx.x;
  int tx = threadIdx.x;

  int base = offset_r * cols + offset_c;

  int b_index_x = bx;
  int b_index_y = blk - 1 - bx;

  int index = base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x +
              tx + (cols + 1);
  int index_n =
      base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + tx + (1);
  int index_w =
      base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + (cols);
  int index_nw = base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x;

  if (tx == 0) {
    SCORE(tx, 0) = input_itemsets_d[index_nw + tx];
  }

  __syncthreads();

  for (int ty = 0; ty < BLOCK_SIZE; ty++) {
    REF(ty, tx) = reference_d[index + cols * ty];
  }

  __syncthreads();

  SCORE((tx + 1), 0) = input_itemsets_d[index_w + cols * tx];

  __syncthreads();

  SCORE(0, (tx + 1)) = input_itemsets_d[index_n];

  __syncthreads();

  for (int m = 0; m < BLOCK_SIZE; m++) {
    if (tx <= m) {
      int t_index_x = tx + 1;
      int t_index_y = m - tx + 1;

      SCORE(t_index_y, t_index_x) =
          device_maximum(SCORE((t_index_y - 1), (t_index_x - 1)) +
                             REF((t_index_y - 1), (t_index_x - 1)),
                         SCORE((t_index_y), (t_index_x - 1)) - (penalty),
                         SCORE((t_index_y - 1), (t_index_x)) - (penalty));
    }
    __syncthreads();
  }

  __syncthreads();

  for (int m = BLOCK_SIZE - 2; m >= 0; m--) {
    if (tx <= m) {
      int t_index_x = tx + BLOCK_SIZE - m;
      int t_index_y = BLOCK_SIZE - tx;

      SCORE(t_index_y, t_index_x) =
          device_maximum(SCORE((t_index_y - 1), (t_index_x - 1)) +
                             REF((t_index_y - 1), (t_index_x - 1)),
                         SCORE((t_index_y), (t_index_x - 1)) - (penalty),
                         SCORE((t_index_y - 1), (t_index_x)) - (penalty));
    }

    __syncthreads();
  }

  for (int ty = 0; ty < BLOCK_SIZE; ty++) {
    input_itemsets_d[index + cols * ty] = SCORE((ty + 1), (tx + 1));
  }
}

__global__ void nw_kernel2(int *reference_d, int *input_itemsets_d,
                           int *output_itemsets_d, int cols, int penalty,
                           int blk, int block_width, int worksize,
                           int offset_r, int offset_c) {
  __shared__ int input_itemsets_l[(BLOCK_SIZE + 1) * (BLOCK_SIZE + 1)];
  __shared__ int reference_l[BLOCK_SIZE * BLOCK_SIZE];

  int bx = blockIdx.x;
  int tx = threadIdx.x;

  int base = offset_r * cols + offset_c;

  int b_index_x = bx + block_width - blk;
  int b_index_y = block_width - bx - 1;

  int index = base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x +
              tx + (cols + 1);
  int index_n =
      base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + tx + (1);
  int index_w =
      base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x + (cols);
  int index_nw = base + cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x;

  if (tx == 0) SCORE(tx, 0) = input_itemsets_d[index_nw];

  for (int ty = 0; ty < BLOCK_SIZE; ty++) {
    REF(ty, tx) = reference_d[index + cols * ty];
  }

  __syncthreads();

  SCORE((tx + 1), 0) = input_itemsets_d[index_w + cols * tx];

  __syncthreads();

  SCORE(0, (tx + 1)) = input_itemsets_d[index_n];

  __syncthreads();

  for (int m = 0; m < BLOCK_SIZE; m++) {
    if (tx <= m) {
      int t_index_x = tx + 1;
      int t_index_y = m - tx + 1;

      SCORE(t_index_y, t_index_x) =
          device_maximum(SCORE((t_index_y - 1), (t_index_x - 1)) +
                             REF((t_index_y - 1), (t_index_x - 1)),
                         SCORE((t_index_y), (t_index_x - 1)) - (penalty),
                         SCORE((t_index_y - 1), (t_index_x)) - (penalty));
    }
    __syncthreads();
  }

  for (int m = BLOCK_SIZE - 2; m >= 0; m--) {
    if (tx <= m) {
      int t_index_x = tx + BLOCK_SIZE - m;
      int t_index_y = BLOCK_SIZE - tx;

      SCORE(t_index_y, t_index_x) =
          device_maximum(SCORE((t_index_y - 1), (t_index_x - 1)) +
                             REF((t_index_y - 1), (t_index_x - 1)),
                         SCORE((t_index_y), (t_index_x - 1)) - (penalty),
                         SCORE((t_index_y - 1), (t_index_x)) - (penalty));
    }

    __syncthreads();
  }

  for (int ty = 0; ty < BLOCK_SIZE; ty++) {
    input_itemsets_d[index + ty * cols] = SCORE((ty + 1), (tx + 1));
  }
}

static int maximum(int a, int b, int c) {
  int k;
  if (a <= b)
    k = b;
  else
    k = a;
  if (k <= c)
    return (c);
  else
    return (k);
}

/* Same recurrence the blocked kernels evaluate, swept in row major order. */
static void nw_cpu(const int *reference, int *itemsets, int max_rows,
                   int max_cols, int penalty) {
  for (int i = 1; i < max_rows; i++) {
    for (int j = 1; j < max_cols; j++) {
      itemsets[i * max_cols + j] =
          maximum(itemsets[(i - 1) * max_cols + (j - 1)] +
                      reference[i * max_cols + j],
                  itemsets[i * max_cols + (j - 1)] - penalty,
                  itemsets[(i - 1) * max_cols + j] - penalty);
    }
  }
}

static void usage(char **argv) {
  fprintf(stderr, "Usage: %s <max_rows/max_cols> <penalty>\n", argv[0]);
  exit(1);
}

int main(int argc, char **argv) {
  ocelot_bench::init();

  printf("WG size of kernel = %d \n", BLOCK_SIZE);

  int max_rows, max_cols, penalty;
  if (argc == 3 || argc == 4) {
    max_rows = atoi(argv[1]);
    max_cols = atoi(argv[1]);
    penalty = atoi(argv[2]);
  } else {
    usage(argv);
    return 1;
  }

  if (atoi(argv[1]) % 16 != 0) {
    fprintf(stderr, "The dimension values must be a multiple of 16\n");
    exit(1);
  }

  max_rows = max_rows + 1;
  max_cols = max_cols + 1;

  int *reference = (int *)malloc(max_rows * max_cols * sizeof(int));
  int *input_itemsets = (int *)malloc(max_rows * max_cols * sizeof(int));
  int *output_itemsets = (int *)malloc(max_rows * max_cols * sizeof(int));
  int *reference_itemsets = (int *)malloc(max_rows * max_cols * sizeof(int));

  srand(7);

  for (int i = 0; i < max_cols; i++) {
    for (int j = 0; j < max_rows; j++) {
      input_itemsets[i * max_cols + j] = 0;
    }
  }

  for (int i = 1; i < max_rows; i++) {
    input_itemsets[i * max_cols] = rand() % 10 + 1;
  }

  for (int j = 1; j < max_cols; j++) {
    input_itemsets[j] = rand() % 10 + 1;
  }

  for (int i = 1; i < max_cols; i++) {
    for (int j = 1; j < max_rows; j++) {
      reference[i * max_cols + j] =
          blosum62[input_itemsets[i * max_cols]][input_itemsets[j]];
    }
  }

  for (int i = 1; i < max_rows; i++) {
    input_itemsets[i * max_cols] = -i * penalty;
  }
  for (int j = 1; j < max_cols; j++) {
    input_itemsets[j] = -j * penalty;
  }

  memcpy(reference_itemsets, input_itemsets, max_rows * max_cols * sizeof(int));

  int *input_itemsets_d;
  int *output_itemsets_d;
  int *reference_d;

  cudaMalloc((void **)&input_itemsets_d, max_cols * max_rows * sizeof(int));
  cudaMalloc((void **)&reference_d, max_cols * max_rows * sizeof(int));
  cudaMalloc((void **)&output_itemsets_d, max_cols * max_rows * sizeof(int));

  cudaMemcpy(input_itemsets_d, input_itemsets,
             max_cols * max_rows * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(reference_d, reference, max_cols * max_rows * sizeof(int),
             cudaMemcpyHostToDevice);

  int worksize = max_cols - 1;
  printf("worksize = %d\n", worksize);
  int offset_r = 0, offset_c = 0;
  int block_width = worksize / BLOCK_SIZE;

  printf("Processing upper-left matrix\n");
  for (int blk = 1; blk <= worksize / BLOCK_SIZE; blk++) {
    ocelot_bench::begin();
    nw_kernel1<<<blk, BLOCK_SIZE>>>(reference_d, input_itemsets_d,
                                    output_itemsets_d, max_cols, penalty, blk,
                                    block_width, worksize, offset_r, offset_c);
    ocelot_bench::end();
  }

  printf("Processing lower-right matrix\n");
  for (int blk = worksize / BLOCK_SIZE - 1; blk >= 1; blk--) {
    ocelot_bench::begin();
    nw_kernel2<<<blk, BLOCK_SIZE>>>(reference_d, input_itemsets_d,
                                    output_itemsets_d, max_cols, penalty, blk,
                                    block_width, worksize, offset_r, offset_c);
    ocelot_bench::end();
  }

  cudaMemcpy(output_itemsets, input_itemsets_d,
             max_cols * max_rows * sizeof(int), cudaMemcpyDeviceToHost);

  nw_cpu(reference, reference_itemsets, max_rows, max_cols, penalty);

  int errors = 0;
  for (int i = 1; i < max_rows; i++) {
    for (int j = 1; j < max_cols; j++) {
      if (output_itemsets[i * max_cols + j] !=
          reference_itemsets[i * max_cols + j]) {
        errors++;
      }
    }
  }

  cudaFree(input_itemsets_d);
  cudaFree(output_itemsets_d);
  cudaFree(reference_d);

  free(reference);
  free(input_itemsets);
  free(output_itemsets);
  free(reference_itemsets);

  if (errors != 0) {
    printf("Failed! %d mismatches\n", errors);
    return 1;
  }

  ocelot_bench::report();
  printf("Computation Done\n");
  return 0;
}
