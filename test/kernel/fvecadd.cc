#include <cmath>
#include <memory>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  Program kernel(test::runfile("bin/fvecadd.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);
  Dim3 global_size = {32};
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

  /* Prepare data */
  uint64_t buf_size = global_size.x - 2;
  std::unique_ptr<float[]> buf = std::make_unique<float[]>(buf_size);
  for (int i = 0; i < buf_size; i++) {
    buf[i] = i;
  }

  uint64_t addr_c = 0x2000ULL;
  uint64_t addr_a = 0x3000ULL;
  uint64_t addr_b = 0x4000ULL;
  sim.write_mem(addr_a, buf_size * 4, reinterpret_cast<uint8_t *>(buf.get()));
  sim.write_mem(addr_b, buf_size * 4, reinterpret_cast<uint8_t *>(buf.get()));

  /* Set arg */
  uint64_t arg = addr_c;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = addr_a;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = addr_b;
  sim.write_mem(arg_ptr + 16, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = buf_size;
  sim.write_mem(arg_ptr + 24, 8, reinterpret_cast<uint8_t *>(&arg));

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
  auto ans = std::make_unique<float[]>(buf_size);
  sim.read_mem(reinterpret_cast<uint8_t *>(ans.get()), addr_c, buf_size * 4);

  for (int i = 0; i < buf_size; i++) {
    assert(ans[i] == buf[i] * 2.0f);
  }

  test::log(test::LogColor::Green, "Pass");
  return 0;
}
