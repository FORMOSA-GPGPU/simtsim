#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

__kernel void atomic_test(__global volatile int *counter, int N) {
  int tid = get_global_id(0);
  if (tid < N) {
    for (int i = 0; i < 10; i++) {
      atomic_add(counter, 1);
    }
  }
}
)ocl";

static constexpr int N = 1024;

int main() {
  try {
    /* Find platform and device */
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    cl::Platform platform = platforms[0];

    std::vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_ALL, &devices);
    cl::Device device = devices[0];

    /* Create context and command queue */
    cl::Context ctx(device);
    cl::CommandQueue queue(ctx, device);

    /* Build program */
    cl::Program program(ctx, kernel_src);
    try {
      program.build({device});
    } catch (cl::Error &) {
      founding::log(
          founding::LogColor::Red,
          fmt::format("Build error:\n{}",
                      program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device)));
      return 1;
    }

    cl::Kernel kernel(program, "atomic_test");

    /* Create counter buffer initialized to zero */
    int zero = 0;
    cl::Buffer buf_counter(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                           sizeof(int), &zero);

    kernel.setArg(0, buf_counter);
    kernel.setArg(1, N);

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(N),
                               cl::NDRange(32));

    /* Read result */
    int result = 0;
    queue.enqueueReadBuffer(buf_counter, CL_TRUE, 0, sizeof(int), &result);

    if (result != N * 10) {
      founding::log(
          founding::LogColor::Red,
          fmt::format("Mismatch: got {}, expected {}", result, N * 10));
      return 1;
    }

    founding::log(founding::LogColor::Green, "Pass");
    return 0;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
