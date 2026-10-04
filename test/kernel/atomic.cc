#include <cmath>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  Program kernel(test::runfile("bin/atomic.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);
  Dim3 global_size = {1024};
  Dim3 local_size = {32};
  uint64_t info_ptr = 0x8000000ULL;
  int num_blocks = (global_size.x / local_size.x) *
                   (global_size.y / local_size.y) *
                   (global_size.z / local_size.z);
  uint64_t arg_ptr = info_ptr + std::ceil(num_blocks * sizeof(WGInfo) / 8) * 8;
  sim.set_pointer(PtrType::kInfo, info_ptr);
  sim.set_pointer(PtrType::kArg, arg_ptr);
  sim.set_pointer(PtrType::kStackBase, 0x9000000ULL);
  sim.set_pointer(PtrType::kStackSize, 0x100);

  /* Set counter address and initialize to zero */
  uint64_t addr_counter = 0x2000ULL;
  uint64_t zero = 0;
  sim.write_mem(addr_counter, 8, reinterpret_cast<uint8_t *>(&zero));

  /* Set arg */
  uint64_t N = global_size.x;
  uint64_t arg = addr_counter;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = N;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));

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

  /* Read answer */
  uint64_t result;
  sim.read_mem(reinterpret_cast<uint8_t *>(&result), addr_counter, 8);

  assert(result == N * 10);

  test::log(test::LogColor::Green, "Pass");
  return 0;
}
