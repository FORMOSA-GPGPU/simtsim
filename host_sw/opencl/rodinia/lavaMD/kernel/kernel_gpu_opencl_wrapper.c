#ifdef __cplusplus
extern "C" {
#endif

#include "./kernel_gpu_opencl_wrapper.h"

#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "./../main.h"
#include "./../util/opencl/opencl.h"
#include "./../util/timer/timer.h"

void kernel_gpu_opencl_wrapper(par_str par_cpu, dim_str dim_cpu,
                               box_str *box_cpu, FOUR_VECTOR *rv_cpu,
                               fp *qv_cpu, FOUR_VECTOR *fv_cpu) {
  long long time0;
  long long time1;
  long long time2;
  long long time3;
  long long time4;
  long long time5;
  long long time6;

  time0 = get_time();

  cl_int error;

  cl_uint num_platforms;
  error = clGetPlatformIDs(0, NULL, &num_platforms);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_platform_id *platforms =
      (cl_platform_id *)malloc(sizeof(cl_platform_id) * num_platforms);
  error = clGetPlatformIDs(num_platforms, platforms, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_platform_id platform = platforms[0];

  char pbuf[100];
  error =
      clGetPlatformInfo(platform, CL_PLATFORM_VENDOR, sizeof(pbuf), pbuf, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);
  printf("Platform: %s\n", pbuf);

  cl_context_properties context_properties[3] = {
      CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0};

  cl_context context;
  context = clCreateContextFromType(context_properties, CL_DEVICE_TYPE_GPU,
                                    NULL, NULL, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  size_t devices_size;
  error = clGetContextInfo(context, CL_CONTEXT_DEVICES, 0, NULL, &devices_size);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_device_id *devices = (cl_device_id *)malloc(devices_size);
  error = clGetContextInfo(context, CL_CONTEXT_DEVICES, devices_size, devices,
                           NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_device_id device;
  device = devices[0];

  error = clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(pbuf), pbuf, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);
  printf("Device: %s\n", pbuf);

  cl_command_queue command_queue;
#ifdef USE_HOST_CL
  command_queue =
      clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &error);
#else
  command_queue = clCreateCommandQueue(context, device, 0, &error);
#endif
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

#ifndef KERNEL_PATH
#define KERNEL_PATH "./kernel/kernel_gpu_opencl.cl"
#endif
  const char *source = load_kernel_source(KERNEL_PATH);
  size_t sourceSize = strlen(source);

  cl_program program =
      clCreateProgramWithSource(context, 1, &source, &sourceSize, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  char clOptions[110];
  sprintf(clOptions, "-I.");
#ifdef RD_WG_SIZE
  sprintf(clOptions + strlen(clOptions), " -DRD_WG_SIZE=%d", RD_WG_SIZE);
#endif
#ifdef RD_WG_SIZE_0
  sprintf(clOptions + strlen(clOptions), " -DRD_WG_SIZE_0=%d", RD_WG_SIZE_0);
#endif
#ifdef RD_WG_SIZE_0_0
  sprintf(clOptions + strlen(clOptions), " -DRD_WG_SIZE_0_0=%d",
          RD_WG_SIZE_0_0);
#endif

  error = clBuildProgram(program, 1, &device, clOptions, NULL, NULL);
  static char log[65536];
  memset(log, 0, sizeof(log));
  clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1,
                        log, NULL);
  if (strstr(log, "warning:") || strstr(log, "error:"))
    printf("<<<<\n%s\n>>>>\n", log);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_kernel kernel;
  kernel = clCreateKernel(program, "kernel_gpu_opencl", &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  size_t local_work_size[1];
  local_work_size[0] = NUMBER_THREADS;
  size_t global_work_size[1];
  global_work_size[0] = dim_cpu.number_boxes * local_work_size[0];

  printf(
      "# of blocks = %zu, # of threads/block = %zu (ensure that device can "
      "handle)\n",
      global_work_size[0] / local_work_size[0], local_work_size[0]);

  time1 = get_time();

  cl_mem d_par_gpu;
  d_par_gpu =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(par_str), NULL, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_mem d_dim_gpu;
  d_dim_gpu =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(dim_str), NULL, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_mem d_box_gpu;
  d_box_gpu =
      clCreateBuffer(context, CL_MEM_READ_WRITE, dim_cpu.box_mem, NULL, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_mem d_rv_gpu;
  d_rv_gpu = clCreateBuffer(context, CL_MEM_READ_WRITE, dim_cpu.space_mem, NULL,
                            &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_mem d_qv_gpu;
  d_qv_gpu = clCreateBuffer(context, CL_MEM_READ_WRITE, dim_cpu.space_mem2,
                            NULL, &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  cl_mem d_fv_gpu;
  d_fv_gpu = clCreateBuffer(context, CL_MEM_READ_WRITE, dim_cpu.space_mem, NULL,
                            &error);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  time2 = get_time();

  error = clEnqueueWriteBuffer(command_queue, d_par_gpu, 1, 0, sizeof(par_str),
                               &par_cpu, 0, NULL, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clEnqueueWriteBuffer(command_queue, d_dim_gpu, 1, 0, sizeof(dim_str),
                               &dim_cpu, 0, NULL, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clEnqueueWriteBuffer(command_queue, d_box_gpu, 1, 0, dim_cpu.box_mem,
                               box_cpu, 0, NULL, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clEnqueueWriteBuffer(command_queue, d_rv_gpu, 1, 0, dim_cpu.space_mem,
                               rv_cpu, 0, 0, 0);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clEnqueueWriteBuffer(command_queue, d_qv_gpu, 1, 0,
                               dim_cpu.space_mem2, qv_cpu, 0, 0, 0);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clEnqueueWriteBuffer(command_queue, d_fv_gpu, 1, 0, dim_cpu.space_mem,
                               fv_cpu, 0, 0, 0);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  time3 = get_time();

  clSetKernelArg(kernel, 0, sizeof(cl_mem), (void *)&d_par_gpu);
  clSetKernelArg(kernel, 1, sizeof(cl_mem), (void *)&d_dim_gpu);
  clSetKernelArg(kernel, 2, sizeof(cl_mem), (void *)&d_box_gpu);
  clSetKernelArg(kernel, 3, sizeof(cl_mem), (void *)&d_rv_gpu);
  clSetKernelArg(kernel, 4, sizeof(cl_mem), (void *)&d_qv_gpu);
  clSetKernelArg(kernel, 5, sizeof(cl_mem), (void *)&d_fv_gpu);
  clSetKernelArg(kernel, 6, sizeof(FOUR_VECTOR) * NUMBER_PAR_PER_BOX, NULL);
  clSetKernelArg(kernel, 7, sizeof(FOUR_VECTOR) * NUMBER_PAR_PER_BOX, NULL);
  clSetKernelArg(kernel, 8, sizeof(fp) * NUMBER_PAR_PER_BOX, NULL);

#ifdef USE_HOST_CL
  cl_event ev;
  error =
      clEnqueueNDRangeKernel(command_queue, kernel, 1, NULL, global_work_size,
                             local_work_size, 0, NULL, &ev);
#else
  error =
      clEnqueueNDRangeKernel(command_queue, kernel, 1, NULL, global_work_size,
                             local_work_size, 0, NULL, NULL);
#endif
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  error = clFinish(command_queue);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  time4 = get_time();

  error = clEnqueueReadBuffer(command_queue, d_fv_gpu, CL_TRUE, 0,
                              dim_cpu.space_mem, fv_cpu, 0, NULL, NULL);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  time5 = get_time();

  clReleaseKernel(kernel);

  clReleaseProgram(program);

  clReleaseMemObject(d_rv_gpu);
  clReleaseMemObject(d_qv_gpu);
  clReleaseMemObject(d_fv_gpu);
  clReleaseMemObject(d_box_gpu);
  clReleaseMemObject(d_dim_gpu);
  clReleaseMemObject(d_par_gpu);

  error = clFlush(command_queue);
  if (error != CL_SUCCESS) fatal_CL(error, __LINE__);

  clReleaseCommandQueue(command_queue);

  clReleaseContext(context);
  free((void *)source);
  free(devices);
  free(platforms);

  time6 = get_time();

  printf("Time spent in different stages of GPU_CUDA KERNEL:\n");

  printf("%15.12f s, %15.12f %% : GPU: SET DEVICE / DRIVER INIT\n",
         (float)(time1 - time0) / 1000000,
         (float)(time1 - time0) / (float)(time6 - time0) * 100);
  printf("%15.12f s, %15.12f %% : GPU MEM: ALO\n",
         (float)(time2 - time1) / 1000000,
         (float)(time2 - time1) / (float)(time6 - time0) * 100);
  printf("%15.12f s, %15.12f %% : GPU MEM: COPY IN\n",
         (float)(time3 - time2) / 1000000,
         (float)(time3 - time2) / (float)(time6 - time0) * 100);

  printf("%15.12f s, %15.12f %% : GPU: KERNEL\n",
         (float)(time4 - time3) / 1000000,
         (float)(time4 - time3) / (float)(time6 - time0) * 100);
#ifdef USE_HOST_CL
  cl_ulong t_start, t_end;
  clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(cl_ulong),
                          &t_start, NULL);
  clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(cl_ulong),
                          &t_end, NULL);
  printf("kernel_time:%llu\n", t_end - t_start);
  clReleaseEvent(ev);
#endif

  printf("%15.12f s, %15.12f %% : GPU MEM: COPY OUT\n",
         (float)(time5 - time4) / 1000000,
         (float)(time5 - time4) / (float)(time6 - time0) * 100);
  printf("%15.12f s, %15.12f %% : GPU MEM: FRE\n",
         (float)(time6 - time5) / 1000000,
         (float)(time6 - time5) / (float)(time6 - time0) * 100);

  printf("Total time:\n");
  printf("%.12f s\n", (float)(time6 - time0) / 1000000);
}

#ifdef __cplusplus
}
#endif
