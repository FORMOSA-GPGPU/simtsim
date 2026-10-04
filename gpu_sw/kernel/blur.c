#include "usc_macro.h"
#include "usc_type.h"

/* 3x3 2D convolution for RGB (8-bit per channel) */
void blur(uint8_t *out, uint8_t *in, const int width, const int height) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  int sum_r = 0;
  int sum_g = 0;
  int sum_b = 0;
  int count = 0;

  for (int r = -1; r <= 1; r++) {
    for (int c = -1; c <= 1; c++) {
      int cur_row = y + r;
      int cur_col = x + c;

      if (cur_row >= 0 && cur_row < height && cur_col >= 0 && cur_col < width) {
        // Calculate byte offset: (pixel_index * 3 channels)
        int idx = (cur_row * width + cur_col) * 3;

        sum_r += in[idx];
        sum_g += in[idx + 1];
        sum_b += in[idx + 2];
        count++;
      }
    }
  }

  int out_idx = (y * width + x) * 3;
  out[out_idx] = sum_r / count;
  out[out_idx + 1] = sum_g / count;
  out[out_idx + 2] = sum_b / count;
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  /* clang-format off */
  blur(
    (uint8_t *)argv[0],
    (uint8_t *)argv[1],
    (int)argv[2],
    (int)argv[3]
  );
  /* clang-format on */
}
