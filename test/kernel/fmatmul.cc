#include <cmath>
#include <memory>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  Program kernel(test::runfile("bin/fmatmul.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);

  const int M = 512;
  const int N = 512;
  const int K = 512;

  Dim3 global_size = {N, M};
  Dim3 local_size = {8, 8};
  uint64_t info_ptr = 0x8000000ULL;
  int num_blocks = (global_size.x / local_size.x) *
                   (global_size.y / local_size.y) *
                   (global_size.z / local_size.z);
  uint64_t arg_ptr = info_ptr + std::ceil(num_blocks * sizeof(WGInfo) / 8) * 8;
  sim.set_pointer(PtrType::kInfo, info_ptr);
  sim.set_pointer(PtrType::kArg, arg_ptr);
  sim.set_pointer(PtrType::kStackBase, 0x9000000ULL);
  sim.set_pointer(PtrType::kStackSize, 0x100);

  const int size_a = M * K;
  const int size_b = K * N;
  const int size_c = M * N;

  auto buf_a = std::make_unique<float[]>(size_a);
  auto buf_b = std::make_unique<float[]>(size_b);

  for (int i = 0; i < size_a; i++) {
    buf_a[i] = i;
  }
  for (int i = 0; i < size_b; i++) {
    buf_b[i] = i;
  }

  uint64_t addr_c = arg_ptr + 6 * 8;
  uint64_t addr_a = addr_c + size_c * 4;
  uint64_t addr_b = addr_a + size_a * 4;

  sim.write_mem(addr_a, size_a * 4, reinterpret_cast<uint8_t *>(buf_a.get()));
  sim.write_mem(addr_b, size_b * 4, reinterpret_cast<uint8_t *>(buf_b.get()));

  /* Set arg */
  uint64_t arg = addr_c;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = addr_a;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = addr_b;
  sim.write_mem(arg_ptr + 16, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = M;
  sim.write_mem(arg_ptr + 24, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = N;
  sim.write_mem(arg_ptr + 32, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = K;
  sim.write_mem(arg_ptr + 40, 8, reinterpret_cast<uint8_t *>(&arg));

  test::log(test::LogColor::Yellow,
            fmt::format("Launching fmatmul ({}x{}x{})", M, N, K));

#ifdef SIMTSIM_CUDA
  if (config.cuda) {
    sim.launch_kernel_cu(&kernel, "trampoline", global_size, local_size);
  } else
#endif
      if (config.mt2) {
    sim.launch_kernel_mt(&kernel, "trampoline", global_size, local_size);
  } else {
    sim.launch_kernel(&kernel, "trampoline", global_size, local_size);
  }

  auto buf_c = std::make_unique<float[]>(size_c);
  sim.read_mem(reinterpret_cast<uint8_t *>(buf_c.get()), addr_c, size_c * 4);

  test::log(test::LogColor::Yellow, "Start verification");
  for (int row = 0; row < M; row++) {
    for (int col = 0; col < N; col++) {
      float sum = 0.0f;
      for (int k = 0; k < K; k++) {
        sum += buf_a[row * K + k] * buf_b[k * N + col];
      }
      float gpu_val = buf_c[row * N + col];
      float relative_error =
          std::abs(gpu_val - sum) / std::max(std::abs(sum), 1.0f);
      assert(relative_error <= 0.0001f);
    }
  }

  test::log(test::LogColor::Green, "Pass");
  return 0;
}
