#include <cmath>
#include <memory>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  Program kernel(test::runfile("bin/mandelbrot.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);

  int width = 640;
  int height = 480;
  int max_iter = 100;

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

  uint64_t num_pixels = width * height;
  uint64_t addr_img = 0x30000ULL;

  uint64_t arg = addr_img;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = width;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = height;
  sim.write_mem(arg_ptr + 16, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = max_iter;
  sim.write_mem(arg_ptr + 24, 8, reinterpret_cast<uint8_t *>(&arg));

  test::log(test::LogColor::Yellow,
            fmt::format("Launching Mandelbrot ({}x{}, iter={})", width, height,
                        max_iter));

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
  auto buf_out = std::make_unique<uint8_t[]>(num_pixels);
  sim.read_mem(buf_out.get(), addr_img, num_pixels);

  test::log(test::LogColor::Yellow, "Host calculation");
  constexpr double REAL_MIN = -2.0;
  constexpr double REAL_MAX = 1.0;
  constexpr double IMAG_MIN = -1.0;
  constexpr double IMAG_MAX = 1.0;
  constexpr double ESCAPE_RADIUS_SQ = 4.0;

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      double cr = REAL_MIN + (x / (double)width) * (REAL_MAX - REAL_MIN);
      double ci = IMAG_MIN + (y / (double)height) * (IMAG_MAX - IMAG_MIN);

      double zr = 0.0;
      double zi = 0.0;
      int iter = 0;

      while (iter < max_iter) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        if (zr2 + zi2 > ESCAPE_RADIUS_SQ) break;
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        iter++;
      }

      uint8_t expected = (uint8_t)iter;
      uint8_t actual = buf_out[y * width + x];

      if (actual != expected) {
        test::log(
            test::LogColor::Red,
            fmt::format(
                "Mismatch at [{}, {}]\n  Coords: cr={}, ci={}\n  Expected "
                "(CPU): {}\n  Actual   (GPU): {}",
                x, y, cr, ci, (int)expected, (int)actual));
        assert(false && "Verification failed.");
      }
    }
  }

  test::log(test::LogColor::Green, "Pass: All pixels matched CPU reference.");

  test::log(test::LogColor::Green, "Writing result to PNG");
  test::write_png("mandle.png", width, height, 1, buf_out.get());

  return 0;
}
