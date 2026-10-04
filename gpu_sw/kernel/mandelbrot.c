#include "usc_macro.h"
#include "usc_type.h"

void mandelbrot(uint8_t *img, const int width, const int height,
                const int max_iter) {
  int x = get_global_id(0);
  int y = get_global_id(1);

  if (x >= width || y >= height) return;

  // Map pixel to complex plane: x -> [-2.0, 1.0], y -> [-1.0, 1.0]
  double real_min = -2.0f;
  double real_max = 1.0f;
  double imag_min = -1.0f;
  double imag_max = 1.0f;

  double cr = real_min + (x / (double)width) * (real_max - real_min);
  double ci = imag_min + (y / (double)height) * (imag_max - imag_min);

  double zr = 0.0f;
  double zi = 0.0f;
  int iter = 0;

  while (iter < max_iter) {
    double zr2 = zr * zr;
    double zi2 = zi * zi;

    if (zr2 + zi2 > 4.0f) break;

    zi = 2.0f * zr * zi + ci;
    zr = zr2 - zi2 + cr;
    iter++;
  }

  img[y * width + x] = (uint8_t)iter;
}

__attribute__((retain)) void trampoline(uint64_t *argv) {
  mandelbrot((uint8_t *)argv[0], (int)argv[1], (int)argv[2], (int)argv[3]);
}
