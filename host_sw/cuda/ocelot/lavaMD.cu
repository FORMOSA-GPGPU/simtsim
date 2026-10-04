/* CUDA port of host_sw/opencl/rodinia/lavaMD for the GPUOcelot baseline. Same
   kernel, same 128-thread work group, one work group per box, same generated
   particle set. The OpenCL host discards its result, so a CPU reference of the
   same interaction sum is added here. */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/bench.h"

#define fp float

#define NUMBER_PAR_PER_BOX 100
#define NUMBER_THREADS 128

#define DOT(A, B) ((A.x) * (B.x) + (A.y) * (B.y) + (A.z) * (B.z))

typedef struct {
  fp x, y, z;
} THREE_VECTOR;

typedef struct {
  fp v, x, y, z;
} FOUR_VECTOR;

typedef struct nei_str {
  int x, y, z;
  int number;
  long offset;
} nei_str;

typedef struct box_str {
  int x, y, z;
  int number;
  long offset;

  int nn;
  nei_str nei[26];
} box_str;

typedef struct par_str {
  fp alpha;
} par_str;

typedef struct dim_str {
  int cur_arg;
  int arch_arg;
  int cores_arg;
  int boxes1d_arg;

  long number_boxes;
  long box_mem;
  long space_elem;
  long space_mem;
  long space_mem2;
} dim_str;

__global__ void kernel_gpu_cuda(par_str *d_par_gpu, dim_str *d_dim_gpu,
                                box_str *d_box_gpu, FOUR_VECTOR *d_rv_gpu,
                                fp *d_qv_gpu, FOUR_VECTOR *d_fv_gpu) {
  __shared__ FOUR_VECTOR rA_shared[NUMBER_PAR_PER_BOX];
  __shared__ FOUR_VECTOR rB_shared[NUMBER_PAR_PER_BOX];
  __shared__ fp qB_shared[NUMBER_PAR_PER_BOX];

  int bx = blockIdx.x;
  int tx = threadIdx.x;
  int wtx = tx;

  if (bx < d_dim_gpu->number_boxes) {
    fp a2 = 2 * d_par_gpu->alpha * d_par_gpu->alpha;

    int first_i;
    int pointer;
    int k = 0;
    int first_j;
    int j = 0;

    fp r2;
    fp u2;
    fp vij;
    fp fs;
    fp fxij;
    fp fyij;
    fp fzij;
    THREE_VECTOR d;

    first_i = d_box_gpu[bx].offset;

    while (wtx < NUMBER_PAR_PER_BOX) {
      rA_shared[wtx] = d_rv_gpu[first_i + wtx];
      wtx = wtx + NUMBER_THREADS;
    }
    wtx = tx;

    __syncthreads();

    for (k = 0; k < (1 + d_box_gpu[bx].nn); k++) {
      if (k == 0) {
        pointer = bx;
      } else {
        pointer = d_box_gpu[bx].nei[k - 1].number;
      }

      first_j = d_box_gpu[pointer].offset;

      while (wtx < NUMBER_PAR_PER_BOX) {
        rB_shared[wtx] = d_rv_gpu[first_j + wtx];
        qB_shared[wtx] = d_qv_gpu[first_j + wtx];
        wtx = wtx + NUMBER_THREADS;
      }
      wtx = tx;

      __syncthreads();

      while (wtx < NUMBER_PAR_PER_BOX) {
        for (j = 0; j < NUMBER_PAR_PER_BOX; j++) {
          r2 = rA_shared[wtx].v + rB_shared[j].v -
               DOT(rA_shared[wtx], rB_shared[j]);
          u2 = a2 * r2;
          vij = exp(-u2);
          fs = 2 * vij;
          d.x = rA_shared[wtx].x - rB_shared[j].x;
          fxij = fs * d.x;
          d.y = rA_shared[wtx].y - rB_shared[j].y;
          fyij = fs * d.y;
          d.z = rA_shared[wtx].z - rB_shared[j].z;
          fzij = fs * d.z;
          d_fv_gpu[first_i + wtx].v += qB_shared[j] * vij;
          d_fv_gpu[first_i + wtx].x += qB_shared[j] * fxij;
          d_fv_gpu[first_i + wtx].y += qB_shared[j] * fyij;
          d_fv_gpu[first_i + wtx].z += qB_shared[j] * fzij;
        }

        wtx = wtx + NUMBER_THREADS;
      }

      wtx = tx;

      __syncthreads();
    }
  }
}

/* Same interaction sum, walked in the same box and neighbour order. */
static void kernel_cpu(par_str par, dim_str dim, box_str *box,
                       FOUR_VECTOR *rv, fp *qv, FOUR_VECTOR *fv) {
  fp a2 = 2 * par.alpha * par.alpha;

  for (long bx = 0; bx < dim.number_boxes; bx++) {
    long first_i = box[bx].offset;

    for (int k = 0; k < (1 + box[bx].nn); k++) {
      long pointer = (k == 0) ? bx : box[bx].nei[k - 1].number;
      long first_j = box[pointer].offset;

      for (int i = 0; i < NUMBER_PAR_PER_BOX; i++) {
        for (int j = 0; j < NUMBER_PAR_PER_BOX; j++) {
          fp r2 = rv[first_i + i].v + rv[first_j + j].v -
                  DOT(rv[first_i + i], rv[first_j + j]);
          fp u2 = a2 * r2;
          fp vij = exp(-u2);
          fp fs = 2 * vij;
          fp dx = rv[first_i + i].x - rv[first_j + j].x;
          fp fxij = fs * dx;
          fp dy = rv[first_i + i].y - rv[first_j + j].y;
          fp fyij = fs * dy;
          fp dz = rv[first_i + i].z - rv[first_j + j].z;
          fp fzij = fs * dz;
          fv[first_i + i].v += qv[first_j + j] * vij;
          fv[first_i + i].x += qv[first_j + j] * fxij;
          fv[first_i + i].y += qv[first_j + j] * fyij;
          fv[first_i + i].z += qv[first_j + j] * fzij;
        }
      }
    }
  }
}

static int isInteger(char *str) {
  if (*str == '\0') {
    return 0;
  }
  for (; *str != '\0'; str++) {
    if (*str < 48 || *str > 57) {
      return 0;
    }
  }
  return 1;
}

int main(int argc, char *argv[]) {
  ocelot_bench::init();

  par_str par_cpu;
  dim_str dim_cpu;

  printf("WG size of kernel = %d \n", NUMBER_THREADS);

  dim_cpu.arch_arg = 0;
  dim_cpu.cores_arg = 1;
  dim_cpu.boxes1d_arg = 1;

  if (argc == 3) {
    for (dim_cpu.cur_arg = 1; dim_cpu.cur_arg < argc; dim_cpu.cur_arg++) {
      if (strcmp(argv[dim_cpu.cur_arg], "-boxes1d") == 0) {
        if (isInteger(argv[dim_cpu.cur_arg + 1]) == 1) {
          dim_cpu.boxes1d_arg = atoi(argv[dim_cpu.cur_arg + 1]);
          if (dim_cpu.boxes1d_arg < 0) {
            printf("ERROR: Wrong value to -boxes1d argument, cannot be <=0\n");
            return 1;
          }
          dim_cpu.cur_arg = dim_cpu.cur_arg + 1;
        } else {
          printf("ERROR: Value to -boxes1d argument in not a number\n");
          return 1;
        }
      } else {
        printf("ERROR: Unknown argument\n");
        return 1;
      }
    }
    printf("Configuration used: arch = %d, cores = %d, boxes1d = %d\n",
           dim_cpu.arch_arg, dim_cpu.cores_arg, dim_cpu.boxes1d_arg);
  } else {
    printf("Provide boxes1d argument, example: -boxes1d 16");
    return 1;
  }

  par_cpu.alpha = 0.5;

  dim_cpu.number_boxes =
      dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg;

  dim_cpu.space_elem = dim_cpu.number_boxes * NUMBER_PAR_PER_BOX;
  dim_cpu.space_mem = dim_cpu.space_elem * sizeof(FOUR_VECTOR);
  dim_cpu.space_mem2 = dim_cpu.space_elem * sizeof(fp);
  dim_cpu.box_mem = dim_cpu.number_boxes * sizeof(box_str);

  box_str *box_cpu = (box_str *)malloc(dim_cpu.box_mem);

  int nh = 0;
  for (int i = 0; i < dim_cpu.boxes1d_arg; i++) {
    for (int j = 0; j < dim_cpu.boxes1d_arg; j++) {
      for (int k = 0; k < dim_cpu.boxes1d_arg; k++) {
        box_cpu[nh].x = k;
        box_cpu[nh].y = j;
        box_cpu[nh].z = i;
        box_cpu[nh].number = nh;
        box_cpu[nh].offset = nh * NUMBER_PAR_PER_BOX;

        box_cpu[nh].nn = 0;

        for (int l = -1; l < 2; l++) {
          for (int m = -1; m < 2; m++) {
            for (int n = -1; n < 2; n++) {
              if ((((i + l) >= 0 && (j + m) >= 0 && (k + n) >= 0) &&
                   ((i + l) < dim_cpu.boxes1d_arg &&
                    (j + m) < dim_cpu.boxes1d_arg &&
                    (k + n) < dim_cpu.boxes1d_arg)) &&
                  !(l == 0 && m == 0 && n == 0)) {
                box_cpu[nh].nei[box_cpu[nh].nn].x = (k + n);
                box_cpu[nh].nei[box_cpu[nh].nn].y = (j + m);
                box_cpu[nh].nei[box_cpu[nh].nn].z = (i + l);
                box_cpu[nh].nei[box_cpu[nh].nn].number =
                    (box_cpu[nh].nei[box_cpu[nh].nn].z * dim_cpu.boxes1d_arg *
                     dim_cpu.boxes1d_arg) +
                    (box_cpu[nh].nei[box_cpu[nh].nn].y * dim_cpu.boxes1d_arg) +
                    box_cpu[nh].nei[box_cpu[nh].nn].x;
                box_cpu[nh].nei[box_cpu[nh].nn].offset =
                    box_cpu[nh].nei[box_cpu[nh].nn].number * NUMBER_PAR_PER_BOX;

                box_cpu[nh].nn = box_cpu[nh].nn + 1;
              }
            }
          }
        }

        nh = nh + 1;
      }
    }
  }

  srand(0);

  FOUR_VECTOR *rv_cpu = (FOUR_VECTOR *)malloc(dim_cpu.space_mem);
  for (long i = 0; i < dim_cpu.space_elem; i = i + 1) {
    rv_cpu[i].v = (rand() % 10 + 1) / 10.0;
    rv_cpu[i].x = (rand() % 10 + 1) / 10.0;
    rv_cpu[i].y = (rand() % 10 + 1) / 10.0;
    rv_cpu[i].z = (rand() % 10 + 1) / 10.0;
  }

  fp *qv_cpu = (fp *)malloc(dim_cpu.space_mem2);
  for (long i = 0; i < dim_cpu.space_elem; i = i + 1) {
    qv_cpu[i] = (rand() % 10 + 1) / 10.0;
  }

  FOUR_VECTOR *fv_cpu = (FOUR_VECTOR *)malloc(dim_cpu.space_mem);
  FOUR_VECTOR *fv_ref = (FOUR_VECTOR *)malloc(dim_cpu.space_mem);
  for (long i = 0; i < dim_cpu.space_elem; i = i + 1) {
    fv_cpu[i].v = 0;
    fv_cpu[i].x = 0;
    fv_cpu[i].y = 0;
    fv_cpu[i].z = 0;
    fv_ref[i] = fv_cpu[i];
  }

  par_str *d_par_gpu;
  dim_str *d_dim_gpu;
  box_str *d_box_gpu;
  FOUR_VECTOR *d_rv_gpu;
  fp *d_qv_gpu;
  FOUR_VECTOR *d_fv_gpu;

  cudaMalloc((void **)&d_par_gpu, sizeof(par_str));
  cudaMalloc((void **)&d_dim_gpu, sizeof(dim_str));
  cudaMalloc((void **)&d_box_gpu, dim_cpu.box_mem);
  cudaMalloc((void **)&d_rv_gpu, dim_cpu.space_mem);
  cudaMalloc((void **)&d_qv_gpu, dim_cpu.space_mem2);
  cudaMalloc((void **)&d_fv_gpu, dim_cpu.space_mem);

  cudaMemcpy(d_par_gpu, &par_cpu, sizeof(par_str), cudaMemcpyHostToDevice);
  cudaMemcpy(d_dim_gpu, &dim_cpu, sizeof(dim_str), cudaMemcpyHostToDevice);
  cudaMemcpy(d_box_gpu, box_cpu, dim_cpu.box_mem, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rv_gpu, rv_cpu, dim_cpu.space_mem, cudaMemcpyHostToDevice);
  cudaMemcpy(d_qv_gpu, qv_cpu, dim_cpu.space_mem2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_fv_gpu, fv_cpu, dim_cpu.space_mem, cudaMemcpyHostToDevice);

  printf("# of blocks = %ld, # of threads/block = %d\n", dim_cpu.number_boxes,
         NUMBER_THREADS);

  ocelot_bench::begin();
  kernel_gpu_cuda<<<dim_cpu.number_boxes, NUMBER_THREADS>>>(
      d_par_gpu, d_dim_gpu, d_box_gpu, d_rv_gpu, d_qv_gpu, d_fv_gpu);
  ocelot_bench::end();

  cudaMemcpy(fv_cpu, d_fv_gpu, dim_cpu.space_mem, cudaMemcpyDeviceToHost);

  kernel_cpu(par_cpu, dim_cpu, box_cpu, rv_cpu, qv_cpu, fv_ref);

  long errors = 0;
  for (long i = 0; i < dim_cpu.space_elem; i++) {
    const fp *got = &fv_cpu[i].v;
    const fp *expected = &fv_ref[i].v;
    for (int component = 0; component < 4; component++) {
      fp relative_error = fabs(got[component] - expected[component]) /
                          fmax(fabs(expected[component]), (fp)1.0);
      if (relative_error > 0.001f) {
        if (errors < 8) {
          printf("Mismatch at %ld component %d: got %f, expected %f\n", i,
                 component, got[component], expected[component]);
        }
        errors++;
      }
    }
  }

  cudaFree(d_par_gpu);
  cudaFree(d_dim_gpu);
  cudaFree(d_box_gpu);
  cudaFree(d_rv_gpu);
  cudaFree(d_qv_gpu);
  cudaFree(d_fv_gpu);

  free(rv_cpu);
  free(qv_cpu);
  free(fv_cpu);
  free(fv_ref);
  free(box_cpu);

  if (errors != 0) {
    printf("Failed! %ld mismatches\n", errors);
    return 1;
  }

  ocelot_bench::report();
  printf("Passed!\n");
  return 0;
}
