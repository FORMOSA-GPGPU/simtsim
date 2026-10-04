#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <argparse/argparse.hpp>
#include <memory>
#include <vector>

#include "common/util.h"

static const std::string kernel_src = R"ocl(
__kernel void sync_stress(
    __global float *data,
    int iters,
    int compute_work
) {
  int tid = get_local_id(0);
  int gid = get_global_id(0);

  float val = data[gid];

  for (int i = 0; i < iters; i++) {
    for (int j = 0; j < compute_work; j++) {
      val = val * 1.01f + (float)tid;
    }

    barrier(CLK_LOCAL_MEM_FENCE);
  }

  data[gid] = val;
}
)ocl";

static constexpr int DEFAULT_GLOBAL_SIZE = 2048;
static constexpr int DEFAULT_LOCAL_SIZE = 256;
static constexpr int DEFAULT_COMPUTE_WORK = 32;
static constexpr int DEFAULT_ITERS = 16;

int main(int argc, char *argv[]) {
  argparse::ArgumentParser program("cl_sync_stress");
  program.add_argument("-g", "--global-size")
      .help("Total number of work-items")
      .default_value(DEFAULT_GLOBAL_SIZE)
      .scan<'i', int>();
  program.add_argument("-l", "--local-size")
      .help("Work-group size")
      .default_value(DEFAULT_LOCAL_SIZE)
      .scan<'i', int>();
  program.add_argument("-c", "--compute-work")
      .help("Amount of math between barriers")
      .default_value(DEFAULT_COMPUTE_WORK)
      .scan<'i', int>();
  program.add_argument("-i", "--iters")
      .help("Number of barrier iterations")
      .default_value(DEFAULT_ITERS)
      .scan<'i', int>();

  try {
    program.parse_args(argc, argv);
  } catch (const std::exception &e) {
    founding::log(founding::LogColor::Red, e.what());
    fmt::print("{}\n", program.help().str());
    return 1;
  }

  const int global_size = program.get<int>("--global-size");
  const int local_size = program.get<int>("--local-size");
  const int compute_work = program.get<int>("--compute-work");
  const int iters = program.get<int>("--iters");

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

    cl::Kernel kernel(program, "sync_stress");

    /* Initialize host data */
    auto buf = std::make_unique<float[]>(global_size);
    for (int i = 0; i < global_size; i++) {
      buf[i] = static_cast<float>(i);
    }

    /* Create buffer */
    cl::Buffer buf_data(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                        sizeof(float) * global_size, buf.get());

    kernel.setArg(0, buf_data);
    kernel.setArg(1, iters);
    kernel.setArg(2, compute_work);

    queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(global_size),
                               cl::NDRange(local_size));

    /* Read result */
    auto ans = std::make_unique<float[]>(global_size);
    queue.enqueueReadBuffer(buf_data, CL_TRUE, 0, sizeof(float) * global_size,
                            ans.get());

    /* Verify against host computation */
    bool ok = true;
    for (int i = 0; i < global_size; i++) {
      int tid = i % local_size;
      float val = static_cast<float>(i);
      for (int it = 0; it < iters; it++) {
        for (int j = 0; j < compute_work; j++) {
          val = val * 1.01f + static_cast<float>(tid);
        }
      }
      float diff = ans[i] - val;
      if (diff < 0) {
        diff = -diff;
      }
      float tol = val < 0 ? -val : val;
      tol = tol * 1e-3f + 1e-3f;
      if (diff > tol) {
        founding::log(
            founding::LogColor::Red,
            fmt::format("Mismatch at {}: got {}, expected {}", i, ans[i], val));
        ok = false;
      }
    }

    if (ok) {
      founding::log(founding::LogColor::Green, "Pass");
    }

    return ok ? 0 : 1;
  } catch (cl::Error &e) {
    founding::log(founding::LogColor::Red,
                  fmt::format("OpenCL error {}: {}", e.err(), e.what()));
    return 1;
  }
}
