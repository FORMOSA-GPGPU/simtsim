/*
 * =====================================================================================
 *
 *       Filename:  lud.cu
 *
 *    Description:  The main wrapper for the suite
 *
 *        Version:  1.0
 *        Created:  10/22/2009 08:40:34 PM
 *       Revision:  none
 *       Compiler:  gcc
 *
 *         Author:  Liang Wang (lw2aw), lw2aw@virginia.edu
 *        Company:  CS@UVa
 *
 * =====================================================================================
 */

#include <CL/cl.h>
#include <assert.h>
#include <getopt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

#include "common.h"
#ifdef RD_WG_SIZE_0_0
#define BLOCK_SIZE RD_WG_SIZE_0_0
#elif defined(RD_WG_SIZE_0)
#define BLOCK_SIZE RD_WG_SIZE_0
#elif defined(RD_WG_SIZE)
#define BLOCK_SIZE RD_WG_SIZE
#else
#define BLOCK_SIZE 16
#endif

double gettime() {
  struct timeval t;
  gettimeofday(&t, NULL);
  return t.tv_sec + t.tv_usec * 1e-6;
}

static cl_context context;
static cl_command_queue cmd_queue;
static cl_device_type device_type;
static cl_device_id *device_list;
static cl_int num_devices;

static int initialize(int use_gpu) {
  cl_int result;
  cl_platform_id platform_id;

  (void)use_gpu;
  num_devices = 1;
  device_list = new cl_device_id[num_devices];
  if (!device_list) {
    printf("ERROR: new cl_device_id[] failed\n");
    return -1;
  }

  if (clGetPlatformIDs(1, &platform_id, NULL) != CL_SUCCESS) {
    printf("ERROR: clGetPlatformIDs(1,*,0) failed\n");
    return -1;
  }
  result =
      clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_DEFAULT, 1, device_list, NULL);
  if (result != CL_SUCCESS) {
    printf("ERROR: clGetDeviceIDs() failed\n");
    return -1;
  }
  context = clCreateContext(NULL, 1, device_list, NULL, NULL, &result);
  if (!context || result != CL_SUCCESS) {
    printf("ERROR: clCreateContext() failed\n");
    return -1;
  }

  /* create command queue for the first device */
#ifdef USE_HOST_CL
  cmd_queue = clCreateCommandQueue(context, device_list[0],
                                   CL_QUEUE_PROFILING_ENABLE, &result);
#else
  cmd_queue = clCreateCommandQueue(context, device_list[0], 0, &result);
#endif
  if (!cmd_queue || result != CL_SUCCESS) {
    printf("ERROR: clCreateCommandQueue() failed\n");
    return -1;
  }
  return 0;
}

static int shutdown() {
  // release resources
  if (cmd_queue) clReleaseCommandQueue(cmd_queue);
  if (context) clReleaseContext(context);
  if (device_list) delete[] device_list;

  // reset all variables
  cmd_queue = 0;
  context = 0;
  device_list = 0;
  num_devices = 0;
  device_type = 0;

  return 0;
}

static int do_verify = 0;
void lud_cuda(float *d_m, int matrix_dim);

static int read_kernel_file(const char *filename, uint8_t **data,
                            size_t *size) {
  if (filename == NULL || data == NULL || size == NULL) return -1;

  FILE *fp = fopen(filename, "rb");
  if (fp == NULL) return -1;
  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    return -1;
  }
  long length = ftell(fp);
  if (length < 0) {
    fclose(fp);
    return -1;
  }
  rewind(fp);

  uint8_t *buffer = (uint8_t *)calloc((size_t)length + 1, sizeof(uint8_t));
  if (buffer == NULL) {
    fclose(fp);
    return -1;
  }
  size_t bytes_read = fread(buffer, 1, (size_t)length, fp);
  fclose(fp);
  if (bytes_read != (size_t)length) {
    free(buffer);
    return -1;
  }

  *data = buffer;
  *size = bytes_read;
  return 0;
}

static struct option long_options[] = {
    /* name, has_arg, flag, val */
    {"input", 1, NULL, 'i'},
    {"size", 1, NULL, 's'},
    {"verify", 0, NULL, 'v'},
    {0, 0, 0, 0}};

int main(int argc, char *argv[]) {
  printf("WG size of kernel = %d X %d\n", BLOCK_SIZE, BLOCK_SIZE);
  size_t matrix_dim = 32; /* default matrix_dim */
  int opt, option_index = 0;
  func_ret_t ret;
  const char *input_file = NULL;
  float *m, *mm;
  stopwatch sw;

  while ((opt = getopt_long(argc, argv, "::vs:i:", long_options,
                            &option_index)) != -1) {
    switch (opt) {
      case 'i':
        input_file = optarg;
        break;
      case 'v':
        do_verify = 1;
        break;
      case 's':
        matrix_dim = atoi(optarg);
        printf("Generate input matrix internally, size =%ld\n", matrix_dim);
        // fprintf(stderr, "Currently not supported, use -i instead\n");
        // fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n",
        // argv[0]); exit(EXIT_FAILURE);
        break;
      case '?':
        fprintf(stderr, "invalid option\n");
        break;
      case ':':
        fprintf(stderr, "missing argument\n");
        break;
      default:
        fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n",
                argv[0]);
        exit(EXIT_FAILURE);
    }
  }

  if ((optind < argc) || (optind == 1)) {
    fprintf(stderr, "Usage: %s [-v] [-s matrix_size|-i input_file]\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  if (input_file) {
    printf("Reading matrix from file %s\n", input_file);
    ret = create_matrix_from_file(&m, input_file, (int *)&matrix_dim);
    if (ret != RET_SUCCESS) {
      m = NULL;
      fprintf(stderr, "error create matrix from file %s\n", input_file);
      exit(EXIT_FAILURE);
    }
  }

  else if (matrix_dim) {
    printf("Creating matrix internally size=%ld\n", matrix_dim);
    ret = create_matrix(&m, matrix_dim);
    if (ret != RET_SUCCESS) {
      m = NULL;
      fprintf(stderr, "error create matrix internally size=%ld\n", matrix_dim);
      exit(EXIT_FAILURE);
    }
  }

  else {
    printf("No input file specified!\n");
    exit(EXIT_FAILURE);
  }

  if (do_verify) {
    printf("Before LUD\n");
    // print_matrix(m, matrix_dim);
    matrix_duplicate(m, &mm, matrix_dim);
  }

  uint8_t *source = NULL;
  size_t source_size = 0;
  const char *kernel_lud_diag = "lud_diagonal";
  const char *kernel_lud_peri = "lud_perimeter";
  const char *kernel_lud_inter = "lud_internal";
  if (read_kernel_file(KERNEL_PATH, &source, &source_size) != 0) {
    printf("ERROR: unable to open '%s'\n", KERNEL_PATH);
    return -1;
  }

  // Use 1: GPU  0: CPU
  int use_gpu = 1;
  // OpenCL initialization
  if (initialize(use_gpu)) return -1;
  // compile kernel
  cl_int err = 0;
  const char *slist[2] = {(const char *)source, 0};
  cl_program prog =
      clCreateProgramWithSource(context, 1, slist, &source_size, &err);
  if (err != CL_SUCCESS) {
    printf("ERROR: clCreateProgramWithSource() => %d\n", err);
    return -1;
  }
  char clOptions[110];
  //  sprintf(clOptions,"-I../../src");
  sprintf(clOptions, " ");
#ifdef BLOCK_SIZE
  sprintf(clOptions + strlen(clOptions), " -DBLOCK_SIZE=%d", BLOCK_SIZE);
#endif

  err = clBuildProgram(prog, 0, NULL, clOptions, NULL, NULL);
  {  // show warnings/errors
     // static char log[65536]; memset(log, 0, sizeof(log));
     // cl_device_id device_id = 0;
     // err = clGetContextInfo(context, CL_CONTEXT_DEVICES, sizeof(device_id),
     // &device_id, NULL); clGetProgramBuildInfo(prog, device_id,
     // CL_PROGRAM_BUILD_LOG, sizeof(log)-1, log, NULL); if(err ||
     // strstr(log,"warning:") || strstr(log, "error:"))
     // printf("<<<<\n%s\n>>>>\n", log);
  }
  if (err != CL_SUCCESS) {
    printf("ERROR: clBuildProgram() => %d\n", err);
    return -1;
  }
  free(source);

  cl_kernel diagnal;
  cl_kernel perimeter;
  cl_kernel internal;
  diagnal = clCreateKernel(prog, kernel_lud_diag, &err);
  perimeter = clCreateKernel(prog, kernel_lud_peri, &err);
  internal = clCreateKernel(prog, kernel_lud_inter, &err);
  if (err != CL_SUCCESS) {
    printf("ERROR: clCreateKernel() 0 => %d\n", err);
    return -1;
  }
  clReleaseProgram(prog);

  // size_t local_work[3] = { 1, 1, 1 };
  // size_t global_work[3] = {1, 1, 1 };

  cl_mem d_m;
  d_m = clCreateBuffer(context, CL_MEM_READ_WRITE,
                       matrix_dim * matrix_dim * sizeof(float), NULL, &err);
  if (err != CL_SUCCESS) {
    printf("ERROR: clCreateBuffer d_m (size:%ld) => %d\n",
           matrix_dim * matrix_dim, err);
    return -1;
  }

  cl_ulong total_kernel_time = 0;

#ifdef USE_HOST_CL
#define ENQUEUE_LUD_KERNEL_PROFILE(kernel, work_dim, global_work, local_work) \
  do {                                                                        \
    cl_event ev;                                                              \
    err = clEnqueueNDRangeKernel(cmd_queue, kernel, work_dim, NULL,           \
                                 global_work, local_work, 0, NULL, &ev);      \
    if (err == CL_SUCCESS) {                                                  \
      clWaitForEvents(1, &ev);                                                \
      cl_ulong t_start, t_end;                                                \
      clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START,                 \
                              sizeof(cl_ulong), &t_start, NULL);              \
      clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(cl_ulong), \
                              &t_end, NULL);                                  \
      total_kernel_time += (t_end - t_start);                                 \
      clReleaseEvent(ev);                                                     \
    }                                                                         \
  } while (0)
#else
#define ENQUEUE_LUD_KERNEL_PROFILE(kernel, work_dim, global_work, local_work)  \
  err = clEnqueueNDRangeKernel(cmd_queue, kernel, work_dim, NULL, global_work, \
                               local_work, 0, NULL, NULL)
#endif

  /* beginning of timing point */
  stopwatch_start(&sw);
  err =
      clEnqueueWriteBuffer(cmd_queue, d_m, 1, 0,
                           matrix_dim * matrix_dim * sizeof(float), m, 0, 0, 0);
  if (err != CL_SUCCESS) {
    printf("ERROR: clEnqueueWriteBuffer d_m (size:%ld) => %d\n",
           matrix_dim * matrix_dim, err);
    return -1;
  }

  int i = 0;
  for (i = 0; i < matrix_dim - BLOCK_SIZE; i += BLOCK_SIZE) {
    clSetKernelArg(diagnal, 0, sizeof(void *), (void *)&d_m);
    clSetKernelArg(diagnal, 1, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(diagnal, 2, sizeof(cl_int), (void *)&matrix_dim);
    clSetKernelArg(diagnal, 3, sizeof(cl_int), (void *)&i);

    size_t global_work1[3] = {BLOCK_SIZE, 1, 1};
    size_t local_work1[3] = {BLOCK_SIZE, 1, 1};

    ENQUEUE_LUD_KERNEL_PROFILE(diagnal, 2, global_work1, local_work1);
    if (err != CL_SUCCESS) {
      printf("ERROR:  diagnal clEnqueueNDRangeKernel()=>%d failed\n", err);
      return -1;
    }

    clSetKernelArg(perimeter, 0, sizeof(void *), (void *)&d_m);
    clSetKernelArg(perimeter, 1, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(perimeter, 2, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(perimeter, 3, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(perimeter, 4, sizeof(cl_int), (void *)&matrix_dim);
    clSetKernelArg(perimeter, 5, sizeof(cl_int), (void *)&i);

    size_t global_work2[3] = {
        BLOCK_SIZE * 2 * ((matrix_dim - i) / BLOCK_SIZE - 1), 1, 1};
    size_t local_work2[3] = {BLOCK_SIZE * 2, 1, 1};

    ENQUEUE_LUD_KERNEL_PROFILE(perimeter, 2, global_work2, local_work2);
    if (err != CL_SUCCESS) {
      printf("ERROR:  perimeter clEnqueueNDRangeKernel()=>%d failed\n", err);
      return -1;
    }

    clSetKernelArg(internal, 0, sizeof(void *), (void *)&d_m);
    clSetKernelArg(internal, 1, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(internal, 2, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                   (void *)NULL);
    clSetKernelArg(internal, 3, sizeof(cl_int), (void *)&matrix_dim);
    clSetKernelArg(internal, 4, sizeof(cl_int), (void *)&i);

    size_t global_work3[3] = {BLOCK_SIZE * ((matrix_dim - i) / BLOCK_SIZE - 1),
                              BLOCK_SIZE * ((matrix_dim - i) / BLOCK_SIZE - 1),
                              1};
    size_t local_work3[3] = {BLOCK_SIZE, BLOCK_SIZE, 1};

    ENQUEUE_LUD_KERNEL_PROFILE(internal, 2, global_work3, local_work3);
    if (err != CL_SUCCESS) {
      printf("ERROR:  internal clEnqueueNDRangeKernel()=>%d failed\n", err);
      return -1;
    }
  }
  clSetKernelArg(diagnal, 0, sizeof(void *), (void *)&d_m);
  clSetKernelArg(diagnal, 1, sizeof(float) * BLOCK_SIZE * BLOCK_SIZE,
                 (void *)NULL);
  clSetKernelArg(diagnal, 2, sizeof(cl_int), (void *)&matrix_dim);
  clSetKernelArg(diagnal, 3, sizeof(cl_int), (void *)&i);

  size_t global_work1[3] = {BLOCK_SIZE, 1, 1};
  size_t local_work1[3] = {BLOCK_SIZE, 1, 1};
  ENQUEUE_LUD_KERNEL_PROFILE(diagnal, 2, global_work1, local_work1);
  if (err != CL_SUCCESS) {
    printf("ERROR:  diagnal clEnqueueNDRangeKernel()=>%d failed\n", err);
    return -1;
  }

  err =
      clEnqueueReadBuffer(cmd_queue, d_m, 1, 0,
                          matrix_dim * matrix_dim * sizeof(float), m, 0, 0, 0);
  if (err != CL_SUCCESS) {
    printf("ERROR: clEnqueueReadBuffer  d_m (size:%ld) => %d\n",
           matrix_dim * matrix_dim, err);
    return -1;
  }
  clFinish(cmd_queue);
  /* end of timing point */
  stopwatch_stop(&sw);
#ifdef USE_HOST_CL
  printf("kernel_time:%llu\n", (unsigned long long)total_kernel_time);
#endif
#undef ENQUEUE_LUD_KERNEL_PROFILE
  printf("Time consumed(ms): %lf\n", 1000 * get_interval_by_sec(&sw));

  clReleaseMemObject(d_m);
  clReleaseKernel(diagnal);
  clReleaseKernel(perimeter);
  clReleaseKernel(internal);

  if (do_verify) {
    printf("After LUD\n");
    // print_matrix(m, matrix_dim);
    printf(">>>Verify<<<<\n");
    lud_verify(mm, m, matrix_dim);
    free(mm);
  }

  free(m);

  if (shutdown()) return -1;
}

/* ----------  end of function main  ---------- */
