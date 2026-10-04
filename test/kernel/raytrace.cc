#include <memory>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  /* local_size cannot exceed 64, stack overflow will occur */
  Program kernel(test::runfile("bin/raytrace.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);

  int width = 640;
  int height = 480;

  Dim3 global_size = {(uint32_t)width, (uint32_t)height};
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

  /* RGB: 3 bytes per pixel */
  int bytes_per_pixel = 3;
  uint64_t total_bytes = (uint64_t)width * height * bytes_per_pixel;
  uint64_t addr_img = arg_ptr + 3 * 8;

  uint64_t arg = addr_img;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = width;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = height;
  sim.write_mem(arg_ptr + 16, 8, reinterpret_cast<uint8_t *>(&arg));

  test::log(test::LogColor::Yellow,
            fmt::format("Launching Raytracer ({}x{}, RGB)", width, height));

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

  test::log(test::LogColor::Yellow, "Read result");
  auto buf_out = std::make_unique<uint8_t[]>(total_bytes);
  sim.read_mem(buf_out.get(), addr_img, total_bytes);

  test::log(test::LogColor::Yellow, "Start verification");
  int gold_w, gold_h, gold_ch;
  auto gold = test::read_png(test::runfile("test/asset/raytrace.png"), &gold_w,
                             &gold_h, &gold_ch, 3);
  if (!gold) {
    test::log(test::LogColor::Red, "Could not open golden image");
    assert(false && "Missing golden image.");
  }

  test::write_png("raytrace.png", width, height, 3, buf_out.get());

  for (int i = 0; i < gold_w * gold_h * 3; i += 3) {
    uint8_t r0 = buf_out[i], g0 = buf_out[i + 1], b0 = buf_out[i + 2];
    uint8_t r1 = gold[i], g1 = gold[i + 1], b1 = gold[i + 2];
    if (test::rgb_diff(r0, g0, b0, r1, g1, b1)) {
      test::log(test::LogColor::Red,
                fmt::format("Mismatch at pixel {}: ({},{},{}) vs ({},{},{})",
                            i / 3, r0, g0, b0, r1, g1, b1));
      assert(false && "Verification failed.");
    }
  }

  test::log(test::LogColor::Green, "Pass");

  return 0;
}
