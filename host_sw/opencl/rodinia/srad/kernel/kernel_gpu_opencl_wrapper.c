#include "./kernel_gpu_opencl_wrapper.h"

#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./../main.h"
#include "./../util/opencl/opencl.h"

#ifndef KERNEL_PATH
#define KERNEL_PATH "./kernel/kernel_gpu_opencl.cl"
#endif

#ifndef KERNEL_INCLUDE_PATH
#define KERNEL_INCLUDE_PATH "."
#endif

#define CHECK_CL(expr)                 \
  do {                                 \
    cl_int check_error = (expr);       \
    if (check_error != CL_SUCCESS) {   \
      fatal_CL(check_error, __LINE__); \
    }                                  \
  } while (0)

static cl_mem create_buffer(cl_context context, size_t size) {
  cl_int error;
  cl_mem buffer;

  buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, size, NULL, &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  return buffer;
}

static void set_kernel_arg(cl_kernel kernel, cl_uint index, size_t size,
                           const void *value) {
  CHECK_CL(clSetKernelArg(kernel, index, size, value));
}

void kernel_gpu_opencl_wrapper(fp *image, int nr, int nc, long ne, int niter,
                               fp lambda, long ne_roi, int *i_n, int *i_s,
                               int *j_e, int *j_w, int mem_size_i,
                               int mem_size_j) {
  cl_int error;
  cl_uint num_platforms;
  cl_platform_id *platforms;
  cl_platform_id platform;
  cl_context_properties context_properties[3];
  cl_context context;
  size_t devices_size;
  cl_device_id *devices;
  cl_device_id device;
  cl_command_queue command_queue;
  char pbuf[100];
  char *source;
  size_t source_size;
  cl_program program;
  char cl_options[512];
  char log[65536];
  cl_kernel extract_kernel;
  cl_kernel prepare_kernel;
  cl_kernel reduce_kernel;
  cl_kernel srad_kernel;
  cl_kernel srad2_kernel;
  cl_kernel compress_kernel;
  int mem_size;
  cl_mem d_i;
  cl_mem d_i_n;
  cl_mem d_i_s;
  cl_mem d_j_e;
  cl_mem d_j_w;
  cl_mem d_d_n;
  cl_mem d_d_s;
  cl_mem d_d_w;
  cl_mem d_d_e;
  cl_mem d_c;
  cl_mem d_sums;
  cl_mem d_sums2;
  size_t local_work_size[1];
  size_t global_work_size[1];
  int blocks_x;
  int blocks_work_size;
  int iter;
  int blocks2_work_size;
  size_t global_work_size2[1];
  long no;
  int mul;
  fp total;
  fp total2;
  fp mean_roi;
  fp mean_roi2;
  fp var_roi;
  fp q0sqr;
  unsigned long long total_kernel_time = 0;

  CHECK_CL(clGetPlatformIDs(0, NULL, &num_platforms));
  platforms = (cl_platform_id *)malloc(sizeof(cl_platform_id) * num_platforms);
  if (platforms == NULL) {
    fatal("Error allocating OpenCL platform list");
  }

  CHECK_CL(clGetPlatformIDs(num_platforms, platforms, NULL));
  platform = platforms[0];
  CHECK_CL(clGetPlatformInfo(platform, CL_PLATFORM_VENDOR, sizeof(pbuf), pbuf,
                             NULL));
  printf("Platform: %s\n", pbuf);

  context_properties[0] = CL_CONTEXT_PLATFORM;
  context_properties[1] = (cl_context_properties)platform;
  context_properties[2] = 0;
  context = clCreateContextFromType(context_properties, CL_DEVICE_TYPE_ALL,
                                    NULL, NULL, &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  CHECK_CL(
      clGetContextInfo(context, CL_CONTEXT_DEVICES, 0, NULL, &devices_size));
  devices = (cl_device_id *)malloc(devices_size);
  if (devices == NULL) {
    fatal("Error allocating OpenCL device list");
  }

  CHECK_CL(clGetContextInfo(context, CL_CONTEXT_DEVICES, devices_size, devices,
                            NULL));
  device = devices[0];
  CHECK_CL(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(pbuf), pbuf, NULL));
  printf("Device: %s\n", pbuf);

#ifdef USE_HOST_CL
  command_queue =
      clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &error);
#else
  command_queue = clCreateCommandQueue(context, device, 0, &error);
#endif
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  source = load_kernel_source(KERNEL_PATH);
  source_size = strlen(source);
  program = clCreateProgramWithSource(context, 1, (const char **)&source,
                                      &source_size, &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  snprintf(cl_options, sizeof(cl_options), "-I%s", KERNEL_INCLUDE_PATH);
#ifdef RD_WG_SIZE
  snprintf(cl_options + strlen(cl_options),
           sizeof(cl_options) - strlen(cl_options), " -DRD_WG_SIZE=%d",
           RD_WG_SIZE);
#endif
#ifdef RD_WG_SIZE_0
  snprintf(cl_options + strlen(cl_options),
           sizeof(cl_options) - strlen(cl_options), " -DRD_WG_SIZE_0=%d",
           RD_WG_SIZE_0);
#endif
#ifdef RD_WG_SIZE_0_0
  snprintf(cl_options + strlen(cl_options),
           sizeof(cl_options) - strlen(cl_options), " -DRD_WG_SIZE_0_0=%d",
           RD_WG_SIZE_0_0);
#endif

  error = clBuildProgram(program, 1, &device, cl_options, NULL, NULL);
  memset(log, 0, sizeof(log));
  clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1,
                        log, NULL);
  if (log[0] != '\0' && (error != CL_SUCCESS || strstr(log, "warning:") ||
                         strstr(log, "error:"))) {
    printf("<<<<\n%s\n>>>>\n", log);
  }
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  extract_kernel = clCreateKernel(program, "extract_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }
  prepare_kernel = clCreateKernel(program, "prepare_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }
  reduce_kernel = clCreateKernel(program, "reduce_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }
  srad_kernel = clCreateKernel(program, "srad_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }
  srad2_kernel = clCreateKernel(program, "srad2_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }
  compress_kernel = clCreateKernel(program, "compress_kernel", &error);
  if (error != CL_SUCCESS) {
    fatal_CL(error, __LINE__);
  }

  mem_size = sizeof(fp) * ne;
  d_i = create_buffer(context, mem_size);
  d_i_n = create_buffer(context, mem_size_i);
  d_i_s = create_buffer(context, mem_size_i);
  d_j_e = create_buffer(context, mem_size_j);
  d_j_w = create_buffer(context, mem_size_j);
  d_d_n = create_buffer(context, mem_size);
  d_d_s = create_buffer(context, mem_size);
  d_d_w = create_buffer(context, mem_size);
  d_d_e = create_buffer(context, mem_size);
  d_c = create_buffer(context, mem_size);
  d_sums = create_buffer(context, mem_size);
  d_sums2 = create_buffer(context, mem_size);

  CHECK_CL(clEnqueueWriteBuffer(command_queue, d_i, CL_TRUE, 0, mem_size, image,
                                0, NULL, NULL));
  CHECK_CL(clEnqueueWriteBuffer(command_queue, d_i_n, CL_TRUE, 0, mem_size_i,
                                i_n, 0, NULL, NULL));
  CHECK_CL(clEnqueueWriteBuffer(command_queue, d_i_s, CL_TRUE, 0, mem_size_i,
                                i_s, 0, NULL, NULL));
  CHECK_CL(clEnqueueWriteBuffer(command_queue, d_j_e, CL_TRUE, 0, mem_size_j,
                                j_e, 0, NULL, NULL));
  CHECK_CL(clEnqueueWriteBuffer(command_queue, d_j_w, CL_TRUE, 0, mem_size_j,
                                j_w, 0, NULL, NULL));

  local_work_size[0] = NUMBER_THREADS;
#ifdef USE_HOST_CL
#define ENQUEUE_KERNEL_PROFILE(kernel, work_dim, global_work, local_work)     \
  do {                                                                        \
    cl_event ev;                                                              \
    CHECK_CL(clEnqueueNDRangeKernel(command_queue, kernel, work_dim, NULL,    \
                                    global_work, local_work, 0, NULL, &ev));  \
    CHECK_CL(clWaitForEvents(1, &ev));                                        \
    cl_ulong t_start, t_end;                                                  \
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(cl_ulong), \
                            &t_start, NULL);                                  \
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(cl_ulong),   \
                            &t_end, NULL);                                    \
    total_kernel_time += (t_end - t_start);                                   \
    clReleaseEvent(ev);                                                       \
  } while (0)
#else
#define ENQUEUE_KERNEL_PROFILE(kernel, work_dim, global_work, local_work) \
  CHECK_CL(clEnqueueNDRangeKernel(command_queue, kernel, work_dim, NULL,  \
                                  global_work, local_work, 0, NULL, NULL))
#endif

  blocks_x = ne / (int)local_work_size[0];
  if (ne % (int)local_work_size[0] != 0) {
    blocks_x = blocks_x + 1;
  }
  blocks_work_size = blocks_x;
  global_work_size[0] = blocks_work_size * local_work_size[0];
  printf("max # of workgroups = %d, # of threads/workgroup = %d\n",
         (int)(global_work_size[0] / local_work_size[0]),
         (int)local_work_size[0]);

  set_kernel_arg(extract_kernel, 0, sizeof(long), &ne);
  set_kernel_arg(extract_kernel, 1, sizeof(cl_mem), &d_i);
  ENQUEUE_KERNEL_PROFILE(extract_kernel, 1, global_work_size, local_work_size);

  set_kernel_arg(prepare_kernel, 0, sizeof(long), &ne);
  set_kernel_arg(prepare_kernel, 1, sizeof(cl_mem), &d_i);
  set_kernel_arg(prepare_kernel, 2, sizeof(cl_mem), &d_sums);
  set_kernel_arg(prepare_kernel, 3, sizeof(cl_mem), &d_sums2);

  set_kernel_arg(reduce_kernel, 0, sizeof(long), &ne);
  set_kernel_arg(reduce_kernel, 3, sizeof(cl_mem), &d_sums);
  set_kernel_arg(reduce_kernel, 4, sizeof(cl_mem), &d_sums2);

  set_kernel_arg(srad_kernel, 0, sizeof(fp), &lambda);
  set_kernel_arg(srad_kernel, 1, sizeof(int), &nr);
  set_kernel_arg(srad_kernel, 2, sizeof(int), &nc);
  set_kernel_arg(srad_kernel, 3, sizeof(long), &ne);
  set_kernel_arg(srad_kernel, 4, sizeof(cl_mem), &d_i_n);
  set_kernel_arg(srad_kernel, 5, sizeof(cl_mem), &d_i_s);
  set_kernel_arg(srad_kernel, 6, sizeof(cl_mem), &d_j_e);
  set_kernel_arg(srad_kernel, 7, sizeof(cl_mem), &d_j_w);
  set_kernel_arg(srad_kernel, 8, sizeof(cl_mem), &d_d_n);
  set_kernel_arg(srad_kernel, 9, sizeof(cl_mem), &d_d_s);
  set_kernel_arg(srad_kernel, 10, sizeof(cl_mem), &d_d_w);
  set_kernel_arg(srad_kernel, 11, sizeof(cl_mem), &d_d_e);
  set_kernel_arg(srad_kernel, 13, sizeof(cl_mem), &d_c);
  set_kernel_arg(srad_kernel, 14, sizeof(cl_mem), &d_i);

  set_kernel_arg(srad2_kernel, 0, sizeof(fp), &lambda);
  set_kernel_arg(srad2_kernel, 1, sizeof(int), &nr);
  set_kernel_arg(srad2_kernel, 2, sizeof(int), &nc);
  set_kernel_arg(srad2_kernel, 3, sizeof(long), &ne);
  set_kernel_arg(srad2_kernel, 4, sizeof(cl_mem), &d_i_n);
  set_kernel_arg(srad2_kernel, 5, sizeof(cl_mem), &d_i_s);
  set_kernel_arg(srad2_kernel, 6, sizeof(cl_mem), &d_j_e);
  set_kernel_arg(srad2_kernel, 7, sizeof(cl_mem), &d_j_w);
  set_kernel_arg(srad2_kernel, 8, sizeof(cl_mem), &d_d_n);
  set_kernel_arg(srad2_kernel, 9, sizeof(cl_mem), &d_d_s);
  set_kernel_arg(srad2_kernel, 10, sizeof(cl_mem), &d_d_w);
  set_kernel_arg(srad2_kernel, 11, sizeof(cl_mem), &d_d_e);
  set_kernel_arg(srad2_kernel, 12, sizeof(cl_mem), &d_c);
  set_kernel_arg(srad2_kernel, 13, sizeof(cl_mem), &d_i);

  printf("Iterations Progress: ");
  for (iter = 0; iter < niter; iter++) {
    printf("%d ", iter);
    fflush(NULL);

    ENQUEUE_KERNEL_PROFILE(prepare_kernel, 1, global_work_size,
                           local_work_size);

    blocks2_work_size = blocks_work_size;
    global_work_size2[0] = global_work_size[0];
    no = ne;
    mul = 1;
    while (blocks2_work_size != 0) {
      set_kernel_arg(reduce_kernel, 1, sizeof(long), &no);
      set_kernel_arg(reduce_kernel, 2, sizeof(int), &mul);
      set_kernel_arg(reduce_kernel, 5, sizeof(int), &blocks2_work_size);
      ENQUEUE_KERNEL_PROFILE(reduce_kernel, 1, global_work_size2,
                             local_work_size);

      no = blocks2_work_size;
      if (blocks2_work_size == 1) {
        blocks2_work_size = 0;
      } else {
        mul = mul * NUMBER_THREADS;
        blocks_x = blocks2_work_size / (int)local_work_size[0];
        if (blocks2_work_size % (int)local_work_size[0] != 0) {
          blocks_x = blocks_x + 1;
        }
        blocks2_work_size = blocks_x;
        global_work_size2[0] = blocks2_work_size * local_work_size[0];
      }
    }

    CHECK_CL(clEnqueueReadBuffer(command_queue, d_sums, CL_TRUE, 0, sizeof(fp),
                                 &total, 0, NULL, NULL));
    CHECK_CL(clEnqueueReadBuffer(command_queue, d_sums2, CL_TRUE, 0, sizeof(fp),
                                 &total2, 0, NULL, NULL));

    mean_roi = total / (fp)ne_roi;
    mean_roi2 = mean_roi * mean_roi;
    var_roi = (total2 / (fp)ne_roi) - mean_roi2;
    q0sqr = var_roi / mean_roi2;
    set_kernel_arg(srad_kernel, 12, sizeof(fp), &q0sqr);

    ENQUEUE_KERNEL_PROFILE(srad_kernel, 1, global_work_size, local_work_size);
    ENQUEUE_KERNEL_PROFILE(srad2_kernel, 1, global_work_size, local_work_size);
  }
  printf("\n");

  set_kernel_arg(compress_kernel, 0, sizeof(long), &ne);
  set_kernel_arg(compress_kernel, 1, sizeof(cl_mem), &d_i);
  ENQUEUE_KERNEL_PROFILE(compress_kernel, 1, global_work_size, local_work_size);
  CHECK_CL(clFinish(command_queue));
  CHECK_CL(clEnqueueReadBuffer(command_queue, d_i, CL_TRUE, 0, mem_size, image,
                               0, NULL, NULL));

#ifdef USE_HOST_CL
  printf("kernel_time:%llu\n", total_kernel_time);
#endif

#undef ENQUEUE_KERNEL_PROFILE

  clReleaseKernel(extract_kernel);
  clReleaseKernel(prepare_kernel);
  clReleaseKernel(reduce_kernel);
  clReleaseKernel(srad_kernel);
  clReleaseKernel(srad2_kernel);
  clReleaseKernel(compress_kernel);
  clReleaseProgram(program);
  clReleaseMemObject(d_i);
  clReleaseMemObject(d_c);
  clReleaseMemObject(d_i_n);
  clReleaseMemObject(d_i_s);
  clReleaseMemObject(d_j_e);
  clReleaseMemObject(d_j_w);
  clReleaseMemObject(d_d_n);
  clReleaseMemObject(d_d_s);
  clReleaseMemObject(d_d_e);
  clReleaseMemObject(d_d_w);
  clReleaseMemObject(d_sums);
  clReleaseMemObject(d_sums2);
  CHECK_CL(clFlush(command_queue));
  clReleaseCommandQueue(command_queue);
  clReleaseContext(context);
  free(source);
  free(devices);
  free(platforms);
}
