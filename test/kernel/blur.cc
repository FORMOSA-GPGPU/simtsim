#include <cmath>
#include <memory>

#include "core/types.h"
#include "program.h"
#include "sim_device.h"
#include "util.h"

int main(int argc, char **argv) {
  SimDeviceConfig config = test::parse_config(argc - 1, argv + 1);
  SimDevice sim = SimDevice(0x10000000ULL, config);
  Program kernel(test::runfile("bin/blur.elf"), config.ct, config.aot,
                 config.simd, config.cuda, config.bench);

  int width = 640;
  int height = 480;
  int channels = 3;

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

  uint64_t buf_size = (uint64_t)width * height * channels;
  uint64_t addr_out = arg_ptr + 4 * 8;
  uint64_t addr_in = addr_out + buf_size;

  int img_w, img_h, img_ch;
  auto buf_in = test::read_png(test::runfile("test/asset/blur_640x480.jpg"),
                               &img_w, &img_h, &img_ch, 3);
  if (!buf_in) {
    test::log(test::LogColor::Red, "Error loading image");
    assert(false && "Missing input image.");
  }

  sim.write_mem(addr_in, buf_size, buf_in.get());

  uint64_t arg = addr_out;
  sim.write_mem(arg_ptr, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = addr_in;
  sim.write_mem(arg_ptr + 8, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = width;
  sim.write_mem(arg_ptr + 16, 8, reinterpret_cast<uint8_t *>(&arg));
  arg = height;
  sim.write_mem(arg_ptr + 24, 8, reinterpret_cast<uint8_t *>(&arg));

  test::log(test::LogColor::Yellow, "Launching kernel");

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

  auto buf_out = std::make_unique<uint8_t[]>(buf_size);
  sim.read_mem(buf_out.get(), addr_out, buf_size);

  test::write_png("blur.png", width, height, 3, buf_out.get());

  test::log(test::LogColor::Yellow, "Start verification");
  for (int row = 0; row < height; row++) {
    for (int col = 0; col < width; col++) {
      int sum_r = 0, sum_g = 0, sum_b = 0, count = 0;

      /* 3x3 window loop */
      for (int r = -1; r <= 1; r++) {
        for (int c = -1; c <= 1; c++) {
          int cur_row = row + r;
          int cur_col = col + c;
          if (cur_row >= 0 && cur_row < height && cur_col >= 0 &&
              cur_col < width) {
            int idx = (cur_row * width + cur_col) * channels;
            sum_r += buf_in[idx + 0];
            sum_g += buf_in[idx + 1];
            sum_b += buf_in[idx + 2];
            count++;
          }
        }
      }

      uint8_t expected_r = (uint8_t)(sum_r / count);
      uint8_t expected_g = (uint8_t)(sum_g / count);
      uint8_t expected_b = (uint8_t)(sum_b / count);

      int out_idx = (row * width + col) * channels;
      uint8_t actual_r = buf_out[out_idx + 0];
      uint8_t actual_g = buf_out[out_idx + 1];
      uint8_t actual_b = buf_out[out_idx + 2];

      if (test::rgb_diff(actual_r, actual_g, actual_b, expected_r, expected_g,
                         expected_b)) {
        test::log(
            test::LogColor::Red,
            fmt::format(
                "Mismatch at [{}, {}]:\n  R: Exp {}, Got {}\n  G: Exp {}, Got "
                "{}\n  B: Exp {}, Got {}\n  (Count: {})",
                row, col, (int)expected_r, (int)actual_r, (int)expected_g,
                (int)actual_g, (int)expected_b, (int)actual_b, count));
        assert(false && "Verification failed.");
      }
    }
  }

  test::log(test::LogColor::Green, "Pass");

  return 0;
}
